import torch
import torch.nn as nn
from transformers import BartConfig
from transformers.models.bart.modeling_bart import BartDecoder, BartEncoder
from transformers.modeling_outputs import Seq2SeqLMOutput
from config import SPECIAL_TOKENS

EC_START_IDX = 1
EC_PAD_IDX = 0  # ec vocab
EC_PAD_LABEL = -100
EC_LEN = 3
# EC special ids
SPECIAL_EC = ["Hydrolase and others", "Transport"]
SPECIAL_EC_IDS = [0, 2]


def _repeat_tensor_for_beams(item, beam_width: int, dim: int = 0):
    """Repeats a tensor along a given dimension for beam search."""
    return item.repeat_interleave(beam_width, dim=dim)


class LMheadEC(nn.Module):
    def __init__(self, d_model, vocab_sizes):
        super().__init__()
        self.lm_head = nn.ModuleList(
            [nn.Linear(d_model, vocab_size, bias=False) for vocab_size in vocab_sizes]
        )

    def forward(self, hidden_states):
        logits = []
        for i in range(EC_LEN):
            logits.append(self.lm_head[i](hidden_states[:, i, :]))
        return logits


def top_k_batch_sampling(
    model,
    bos_token_id,
    eos_token_id,
    pad_token_id,
    top_k,
    max_length,
    temperature,
    input_ids,
    attention_mask,
    device,
    num_samples=1,
    initial_tokens=None,
    token_filter=None,
):

    model.eval()
    torch.set_grad_enabled(False)

    batch_size = input_ids.size(0)

    # Expand inputs for multiple samples per input
    encoder_hidden_states = input_ids.repeat_interleave(num_samples, dim=0)
    encoder_mask = attention_mask.repeat_interleave(num_samples, dim=0)

    # Initialize generation
    if initial_tokens is not None:
        # If initial tokens provided, start with them (prepending BOS token)
        initial_seq = torch.cat(
            [
                torch.full((1, 1), bos_token_id, dtype=torch.long, device=device),
                initial_tokens,
            ],
            dim=1,
        )
        decoder_input_ids = _repeat_tensor_for_beams(initial_seq, num_samples, dim=0)
    else:
        decoder_input_ids = torch.full(
            (batch_size * num_samples, 1), bos_token_id, dtype=torch.long, device=device
        )
    decoder_attention_mask = torch.ones_like(decoder_input_ids, device=device)

    # Track finished sequences
    is_finished = torch.zeros(batch_size * num_samples, dtype=torch.bool, device=device)
    scores = torch.zeros(batch_size * num_samples, device=device)

    # Generate tokens
    for cur_len in range(1, max_length + 1):
        with torch.no_grad():
            # Get predictions
            outputs = model._decoder_forward(
                reaction_ids=decoder_input_ids,
                reaction_mask=decoder_attention_mask,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_mask,
                use_cache=True,
                return_attention=True,
            )

            # Get logits for next token
            logits = model.lm_head(outputs.last_hidden_state[:, -1])
            if token_filter is not None:
                filter_mask = torch.ones_like(logits, dtype=torch.bool)
                for i, tf in enumerate(token_filter):
                    filter_mask[i, tf] = False
                logits = logits.masked_fill(filter_mask, float("-inf"))

            logits = logits / temperature

            # Apply top-k filtering
            top_k_logits, top_k_indices = torch.topk(
                logits, min(top_k, logits.size(-1))
            )
            probs = torch.softmax(top_k_logits, dim=-1)

            # Sample next tokens
            next_token_indices = torch.multinomial(probs, num_samples=1)
            next_tokens = torch.gather(top_k_indices, -1, next_token_indices)

            # Update scores with log probabilities
            next_scores = torch.gather(probs, -1, next_token_indices)
            scores = scores + (~is_finished).float() * torch.log(next_scores).squeeze(
                -1
            )

            # Append tokens
            decoder_input_ids = torch.cat([decoder_input_ids, next_tokens], dim=-1)
            decoder_attention_mask = torch.cat(
                [decoder_attention_mask, torch.ones_like(next_tokens)], dim=-1
            )

            # Update finished state
            is_finished = is_finished | (next_tokens.squeeze(-1) == eos_token_id)

            # Stop if all sequences are finished
            if is_finished.all():
                break

    # Reshape outputs for multiple samples
    decoder_input_ids = decoder_input_ids.view(batch_size, num_samples, -1)
    scores = scores.view(batch_size, num_samples)
    dummy = None
    # return decoder_input_ids, scores
    return decoder_input_ids, dummy, scores, dummy, dummy


def beam_search(
    model,
    bos_token_id,
    eos_token_id,
    pad_token_id,
    beam_width,
    max_length,
    length_normalization,
    input_ids,
    attention_mask,
    device,
    initial_tokens=None,
    full_input=False,
    token_filter=None,
):

    assert max_length >= 1
    assert beam_width >= 1
    assert length_normalization >= 0.0

    # Ensure model is in eval mode and no gradients are computed
    model.eval()
    torch.set_grad_enabled(False)

    batch_size = input_ids.size(0)
    dim0_indexer = torch.arange(batch_size, device=device)

    # Repeat encoder outputs for each beam
    flat_encoder_hidden_states = _repeat_tensor_for_beams(input_ids, beam_width, dim=0)
    flat_encoder_mask = _repeat_tensor_for_beams(attention_mask, beam_width, dim=0)

    # The KV cache for decoder attention
    past_key_values = None

    # Initial decoded input_ids (batch_size * beam_width, 1)
    if initial_tokens is not None:
        # If initial tokens provided, start with them (prepending BOS token)
        initial_seq = torch.cat(
            [
                torch.full(
                    (batch_size, 1), bos_token_id, dtype=torch.long, device=device
                ),
                initial_tokens,
            ],
            dim=1,
        )
        decoder_input_ids = _repeat_tensor_for_beams(initial_seq, beam_width, dim=0)
    else:
        decoder_input_ids = torch.full(
            (batch_size * beam_width, 1),
            bos_token_id,
            dtype=torch.long,
            device=device,
        )
    decoder_attention_mask = torch.ones_like(decoder_input_ids, device=device)

    # Initialize beam scores and bookkeeping
    cum_log_probs = torch.zeros(batch_size * beam_width, device=device)
    mask = torch.arange(beam_width, device=device).repeat(batch_size) != 0
    cum_log_probs[mask] = float("-inf")

    is_finished = torch.zeros(batch_size * beam_width, dtype=torch.bool, device=device)
    lengths = torch.ones(batch_size * beam_width, dtype=torch.long, device=device)

    seq_len = 0 if initial_tokens is None else initial_tokens.size(1)
    target_len = max_length + 1 if not full_input else seq_len + 2
    for cur_len in range(seq_len + 1, target_len):

        # Get model predictions
        model.eval()
        with torch.no_grad():
            # Run decoder forward pass
            decoder_outputs = model._decoder_forward(
                reaction_ids=decoder_input_ids,
                reaction_mask=decoder_attention_mask,
                encoder_hidden_states=flat_encoder_hidden_states,
                encoder_attention_mask=flat_encoder_mask,
                use_cache=True,
                return_attention=True,
            )

            # Get logits from model's language model head
            hidden_states = decoder_outputs.last_hidden_state
            logits = model.lm_head(hidden_states)

        if token_filter is not None:
            filter_mask = torch.ones_like(logits, dtype=torch.bool)
            for i, tf in enumerate(token_filter):
                # each sample spans beam_width rows in the batch dim
                filter_mask[i * beam_width : (i + 1) * beam_width, :, tf] = False
            logits = logits.masked_fill(filter_mask, float("-inf"))

        past_key_values = decoder_outputs.past_key_values
        logits = logits[:, -1]  # Take the last token's logits
        log_probs = logits.log_softmax(-1)

        # Handle finished sequences
        log_probs[is_finished, :] = float("-inf")
        log_probs[is_finished, pad_token_id] = 0.0

        vocab_size = logits.size(-1)
        next_scores = cum_log_probs.unsqueeze(-1) + log_probs
        finished_scores = next_scores[is_finished, pad_token_id]
        next_scores[is_finished, pad_token_id] = float("inf")

        # Get top-k candidates
        _, topk_indices = next_scores.view(batch_size, beam_width * vocab_size).topk(
            beam_width, -1
        )
        next_scores[is_finished, pad_token_id] = finished_scores
        topk_scores = next_scores.view(batch_size, beam_width * vocab_size)[
            dim0_indexer.unsqueeze(-1), topk_indices
        ]
        cum_log_probs.copy_(topk_scores.view(-1))

        # Get beam and token indices
        beam_indices = topk_indices // vocab_size
        token_indices = topk_indices % vocab_size

        # Gather indices
        offset = dim0_indexer * beam_width
        gather_beam_idx = (offset.unsqueeze_(1) + beam_indices).view(-1)

        # Update sequences
        decoder_input_ids = decoder_input_ids[gather_beam_idx]
        is_finished = is_finished[gather_beam_idx]
        lengths = lengths[gather_beam_idx]

        # Update KV cache

        new_past_key_values = []
        for layer_cache in past_key_values:
            new_layer_cache = []
            for kv_tensor in layer_cache:
                new_layer_cache.append(kv_tensor[gather_beam_idx])
            new_past_key_values.append(tuple(new_layer_cache))
        past_key_values = tuple(new_past_key_values)

        # Add new tokens
        next_tokens = token_indices.view(-1)
        decoder_input_ids = torch.cat((decoder_input_ids, next_tokens.unsqueeze(1)), 1)
        decoder_attention_mask = torch.cat(
            (decoder_attention_mask, torch.ones_like(next_tokens.unsqueeze(1))), 1
        )

        # Update finished state
        is_finished |= next_tokens == eos_token_id

        if is_finished.all():
            break

        if cur_len < max_length:
            lengths += (~is_finished).long()

    seq_len = decoder_input_ids.size(1) - 1  # TODO added now
    # Create attention mask and prepare output
    decoder_attention_mask = (
        torch.arange(seq_len, device=device) < lengths.unsqueeze(1)
    ).long()

    # Remove BOS and reshape
    decoder_input_ids = decoder_input_ids[:, 1:]
    decoder_input_ids = decoder_input_ids.view(batch_size, beam_width, seq_len)
    decoder_attention_mask = decoder_attention_mask.view(
        batch_size, beam_width, seq_len
    )

    # Get best sequences
    topk_norm_scores = cum_log_probs / lengths.pow(length_normalization)
    topk_norm_scores = topk_norm_scores.view(batch_size, beam_width)
    best_norm_scores, j = topk_norm_scores.topk(beam_width, dim=1)

    best_decoder_input_ids = decoder_input_ids[dim0_indexer.unsqueeze(1), j]
    best_decoder_attention_mask = decoder_attention_mask[dim0_indexer.unsqueeze(1), j]
    return (
        best_decoder_input_ids,
        best_decoder_attention_mask,
        best_norm_scores,
        decoder_outputs.cross_attentions,
        decoder_outputs.attentions,
    )


class RxnPred(nn.Module):
    def __init__(
        self,
        vocab_size,
        ec_vocab_size,
        vocab,
        ec_vocab,
        ec_pos_vocab,
        ec2mets,
        device,
        init_embeds,
        lambda_ec,
        freeze_metabolite_embeddings, 
        use_struct, 
        **kwargs,
    ):

        super().__init__()
        self.vocab_size = vocab_size
        self.vocab = vocab
        self.device = device
        self.init_embeds = init_embeds
        self.use_struct = use_struct
        in_dim = kwargs["esm_dim"] + kwargs["esm_if_dim"] if use_struct else kwargs["esm_dim"]
        self.esm_projector = nn.Sequential(
        nn.Linear(in_dim, 512),  #512     
        nn.GELU(),
        nn.Linear(512, kwargs["d_model"]),  #512
        nn.LayerNorm(kwargs["d_model"]),)

        if kwargs["num_encoder_layers"] == 0:
            self.encoder = None
        else:
            self.encoder_config = BartConfig(
                d_model=kwargs["d_model"],
                encoder_layers=kwargs["num_encoder_layers"],
                encoder_attention_heads=kwargs["nhead"],
                encoder_ffn_dim=kwargs["encoder_ffn_dim"],
                decoder_ffn_dim=kwargs["decoder_ffn_dim"],
                dropout=kwargs["dropout"],
                attention_dropout=kwargs["dropout"],
                activation_dropout=kwargs["dropout"],
                add_final_layer_norm=kwargs["add_final_layer_norm"],
                attn_implementation=kwargs["attn_implementation"],
                max_position_embeddings=kwargs["max_protein_length"],
                scale_embedding=True,
                activation_function="gelu",
                normalize_before=False, 
            )
            self.encoder = BartEncoder(self.encoder_config)

        # Create BART decoder TRAIN_CONFIG
        self.decoder_config = BartConfig(
            vocab_size=vocab_size,
            d_model=kwargs["d_model"],
            decoder_layers=kwargs["num_decoder_layers"],
            decoder_attention_heads=kwargs["nhead"],
            decoder_ffn_dim=kwargs["decoder_ffn_dim"],
            dropout=kwargs["dropout"],
            attention_dropout=kwargs["dropout"],
            activation_dropout=kwargs["dropout"],
            add_final_layer_norm=kwargs["add_final_layer_norm"],
            attn_implementation=kwargs["attn_implementation"],
            max_position_embeddings=kwargs["max_reaction_length"],
            scale_embedding=True,
            use_cache=True,
            activation_function="gelu",
            bos_token_id=SPECIAL_TOKENS["<START>"],
            eos_token_id=SPECIAL_TOKENS["<END>"],
            pad_token_id=SPECIAL_TOKENS["<PAD>"],
            normalize_before=False,  # True, #TODO later change
        )

        self.decoder = BartDecoder(self.decoder_config)
        if init_embeds is not None:
            pretrained_embeds = torch.load(init_embeds)
            embed_dim = pretrained_embeds.shape[1]
            self.embedding = nn.Embedding.from_pretrained(
                pretrained_embeds, freeze=False, padding_idx=SPECIAL_TOKENS["<PAD>"]
            ).to(device)
            # Add projection if dimensions don't match
            if embed_dim != kwargs['d_model']:
                self.embed_projector = nn.Linear(embed_dim, kwargs["d_model"])
            else:
                self.embed_projector = nn.Identity()
            self.embed_projector = self.embed_projector.to(device)

        if freeze_metabolite_embeddings:
            trainable_tokens = ["<START>", "<END>", "<MASK>", "<UNK>", ">>", "."]
            trainable_ids = torch.tensor(
                [SPECIAL_TOKENS[t] for t in trainable_tokens], device=device
            )
            grad_mask = torch.zeros(pretrained_embeds.shape[0], 1, device=device)
            grad_mask[trainable_ids] = 1.0
            self._emb_grad_mask = grad_mask  # keep a handle for asserts
            self.embedding.weight.register_hook(lambda g: g * grad_mask)

        print(f"Initialized embedding {pretrained_embeds.shape}, "
        f"projector={'Identity' if embed_dim==kwargs['d_model'] else 'Linear'}, "
        f"freeze_metabolites={freeze_metabolite_embeddings}")
        
        self.config = self.decoder_config
        self.lm_head = nn.Linear(kwargs["d_model"], vocab_size, bias=False).to(device)
        self.loss_fn = nn.CrossEntropyLoss(ignore_index=-100, reduction="none")
        self.decoder_weight = kwargs.get("decoder_weight", 1.0)

    def forward(
        self,
        seq_id,
        emb,
        emb_mask,
        decoder_input_ids=None,
        decoder_input_mask=None,
        labels=None,
        struct_emb=None,
        ec_input_ids=None,
        ec_labels=None,
        ec_mask=None,
        return_attention=False,
    ):

        emb = emb.to(next(self.esm_projector.parameters()).dtype) #when MLP as projector
        if self.use_struct:
            struct_emb = struct_emb.to(next(self.esm_projector.parameters()).dtype) #when MLP as projector
            encoder_hidden_states = torch.cat([emb, struct_emb], dim=-1)
        else:
            encoder_hidden_states = emb
        encoder_hidden_states = self.esm_projector(encoder_hidden_states) 
        if self.encoder is not None:
            encoder_outputs = self.encoder(
                inputs_embeds=encoder_hidden_states,
                attention_mask=emb_mask,
                return_dict=True,
            )
            encoder_hidden_states = encoder_outputs.last_hidden_state

        concat_encoder_hidden_states = encoder_hidden_states
        concat_encoder_mask = emb_mask
        decoder_outputs = self._decoder_forward(
            reaction_ids=decoder_input_ids,
            reaction_mask=decoder_input_mask,
            encoder_hidden_states=concat_encoder_hidden_states,
            encoder_attention_mask=concat_encoder_mask,
            return_attention=return_attention,
            use_cache=True,
        )

        hidden_states = decoder_outputs.last_hidden_state
        logits = self.lm_head(hidden_states)
        loss = 0
        if labels is not None:
            # per sequence loss
            raw_loss = self.loss_fn(logits.view(-1, logits.size(-1)), labels.view(-1))
            per_token_loss = raw_loss.view(labels.shape[0], -1)
            mask = (labels != -100).float()  # pad tokens are replaced by -100 in labels
            per_sequence_loss = (per_token_loss * mask).sum(dim=1) / (
                mask.sum(dim=1) + 1e-8
            )
            loss = per_sequence_loss.mean()
        
        total_loss = loss
        outputs = Seq2SeqLMOutput(
            loss=total_loss,
            logits=None,
            encoder_last_hidden_state=None,
            encoder_attentions=None,
            decoder_attentions=None,
            cross_attentions=None,
        )


        return outputs

    def _ec_decoder_forward(
        self,
        ec_ids,
        ec_mask,
        encoder_hidden_states,
        encoder_attention_mask,
        use_cache=False,
        past_key_values=None,
        return_attention=False,
    ):
        ec_embeds = self.ec_embedding(ec_ids)
        decode_outputs = self.ec_decoder(
            attention_mask=ec_mask,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=encoder_attention_mask,
            use_cache=use_cache,
            past_key_values=past_key_values,
            inputs_embeds=ec_embeds,
            output_attentions=return_attention,
            return_dict=True,
        )

        return decode_outputs.last_hidden_state

    def _decoder_forward(
        self,
        reaction_ids,
        reaction_mask,
        encoder_hidden_states,
        encoder_attention_mask,
        return_attention=False,
        use_cache=False,
        past_key_values=None,
    ):

        # For evaluation, use no_grad
        # with torch.no_grad():
        if hasattr(self, "embedding"):
            # Use pretrained embeddings with projection
            decoder_embeds = self.embedding(reaction_ids)
            decoder_embeds = self.embed_projector(decoder_embeds)
            decoder_outputs = self.decoder(
                attention_mask=reaction_mask,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
                use_cache=use_cache,
                past_key_values=past_key_values,
                inputs_embeds=decoder_embeds,
                output_attentions=return_attention,
                return_dict=True,
            )
        else:
            decoder_outputs = self.decoder(
                input_ids=reaction_ids,
                attention_mask=reaction_mask,
                encoder_hidden_states=encoder_hidden_states,
                encoder_attention_mask=encoder_attention_mask,
                use_cache=use_cache,
                past_key_values=past_key_values,
                output_attentions=return_attention,
                return_dict=True,
            )
        return decoder_outputs

    def decode_ec(self, encoder_hidden_states, encoder_attention_mask, device):
        self.eval()
        start_id = self.ec_vocab["<START>"]
        batch_size = encoder_hidden_states.size(0)
        ec_input_ids = torch.full(
            (batch_size, 1), start_id, dtype=torch.long, device=device
        )
        all_hidden = []
        all_label_ids = []
        all_pos_labels = []
        past_key_values = None
        ec_attention_mask = torch.ones_like(ec_input_ids)
        for i in range(EC_LEN):
            with torch.no_grad():
                ec_embeds = self.ec_embedding(ec_input_ids)
                decode_outputs = self.ec_decoder(
                    inputs_embeds=ec_embeds,
                    attention_mask=ec_attention_mask,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_attention_mask=encoder_attention_mask,
                    use_cache=False,
                    past_key_values=past_key_values,
                    return_dict=True,
                )
            past_key_values = decode_outputs.past_key_values

            h_i = decode_outputs.last_hidden_state[:, -1, :]
            all_hidden.append(h_i)
            logits_i = self.ec_lm_head.lm_head[i](h_i)
            pos_label_i = torch.argmax(logits_i, dim=-1)
            all_pos_labels.append(pos_label_i)

            token_i = [self.get_ec_pos[i][ind.item()] for ind in pos_label_i]
            # for next step input, global input ids
            token_i_ids = torch.tensor([self.get_ec_tokens[i] for i in token_i]).to(
                device
            )
            ec_input_ids = torch.cat([ec_input_ids, token_i_ids.unsqueeze(1)], dim=1)
            all_label_ids.append(token_i)

            # TODO temp
            ec_attention_mask = torch.cat(
                [ec_attention_mask, torch.ones_like(token_i_ids.unsqueeze(1))], dim=1
            )

        ec_hidden_states = torch.stack(all_hidden, dim=1)
        ec_labels = torch.stack(all_pos_labels, dim=1)
        ec_preds = []
        for tokens in ec_labels:
            digits = [
                self.get_ec_pos[pos][t.item()].split("_")[1]
                for pos, t in enumerate(tokens)
            ]
            if digits[0] in SPECIAL_EC:
                ec_preds.append(f"{digits[0]}.0.0")
            else:
                ec_preds.append(".".join(digits))

        ec_attention_mask = torch.ones((batch_size, EC_LEN), device=device)
        pos_labels = torch.stack(all_pos_labels, dim=1)
        label_0 = pos_labels[:, 0]
        is_special = torch.zeros(batch_size, dtype=torch.bool, device=device)
        for id in SPECIAL_EC_IDS:
            is_special = is_special | (label_0 == id)
        ec_attention_mask[is_special, 1:] = 0

        return ec_preds, ec_hidden_states, ec_attention_mask

    def predict(
        self,
        emb,
        emb_mask,
        struct_emb,
        beam_width=1,
        max_length=250,
        length_normalization=0.0,
        is_precomputed=False,
        use_sampling=False,
        temperature=1.0,
        top_k=5,
        num_samples=1,
        decoder_input_ids=None,
        filter_tokens=False,
    ):
        """
        for inference
        """
        self.eval()
        device = emb.device
        num_beams_or_samples = num_samples if use_sampling else beam_width
        emb = emb.to(next(self.esm_projector.parameters()).dtype) #when MLP as projector
        if self.use_struct:
            struct_emb = struct_emb.to(next(self.esm_projector.parameters()).dtype) #when MLP as projector

        with torch.no_grad():
            if self.use_struct:
                try:
                    encoder_hidden_states = torch.cat([emb, struct_emb], dim=-1)
                except Exception as e:
                    print(f"Error concatenating embeddings: {e}")
                    print(f"emb shape: {emb.shape}, struct_emb shape: {struct_emb.shape}")
                    raise
            else:
                encoder_hidden_states = emb
            encoder_hidden_states = self.esm_projector(encoder_hidden_states)
            
            if self.encoder is not None:
                encoder_hidden_states = self.encoder(
                    inputs_embeds=encoder_hidden_states,
                    attention_mask=emb_mask,
                    return_dict=True,
                ).last_hidden_state
        
         
        concat_encoder_hidden_states = encoder_hidden_states        
        concat_encoder_mask = emb_mask
        token_filter = None  
        if use_sampling:
            predicted_ids, attention_mask, scores, attn, cross_attn = (
                top_k_batch_sampling(
                    model=self,
                    bos_token_id=self.decoder_config.bos_token_id,
                    eos_token_id=self.decoder_config.eos_token_id,
                    pad_token_id=self.decoder_config.pad_token_id,
                    top_k=top_k,
                    max_length=max_length,
                    temperature=temperature,
                    input_ids=concat_encoder_hidden_states,
                    attention_mask=concat_encoder_mask,
                    device=device,
                    num_samples=num_samples,
                    initial_tokens=decoder_input_ids,
                    token_filter=token_filter,
                )
            )
            # Create the attention mask, since sampling function doesn't return one
            attention_mask = (predicted_ids != self.decoder_config.pad_token_id).long()

        else:
            # beam_search returns: (ids, mask, scores, cross_attentions, attentions)
            predicted_ids, attention_mask, scores, attn, cross_attn = beam_search(
                model=self,
                bos_token_id=self.decoder_config.bos_token_id,
                eos_token_id=self.decoder_config.eos_token_id,
                pad_token_id=self.decoder_config.pad_token_id,
                beam_width=beam_width,
                max_length=max_length,
                length_normalization=length_normalization,
                input_ids=concat_encoder_hidden_states,
                attention_mask=concat_encoder_mask,
                device=device,
                initial_tokens=decoder_input_ids,
                token_filter=token_filter,
            )

        return (
            predicted_ids,
            attention_mask,
            scores,
            attn,
            cross_attn,
        )

    def decode_reactions(self, token_ids):
        id_to_token = {v: k for k, v in self.vocab.items()}
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.cpu().tolist()

        reactions = []
        for sequence in token_ids:
            tokens = []
            for token_id in sequence:
                # Skip padding and end tokens
                if token_id == self.decoder_config.pad_token_id:
                    continue
                if token_id == self.decoder_config.bos_token_id:
                    continue
                if token_id == self.decoder_config.eos_token_id:
                    break

                # Convert ID to token and add to list
                if token_id in id_to_token:
                    tokens.append(id_to_token[token_id])

            # Join tokens to create the reaction string
            reaction = "".join(tokens)
            reactions.append(reaction)

        return reactions