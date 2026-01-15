# Ported from streaming-sensevoice project
# Copyright (c) 2024, Zhendong Peng (pzd17@tsinghua.org.cn)

import torch
import numpy as np
from typing import List, Optional
try:
    from asr_decoder import CTCDecoder
    from online_fbank import OnlineFbank
    from funasr.frontends.wav_frontend import load_cmvn
    import torch
    STREAMING_COMPONENTS_AVAILABLE = True
except ImportError:
    STREAMING_COMPONENTS_AVAILABLE = False

from .sensevoice import SenseVoiceSmall # This would need to be the PyTorch model wrapper

class StreamingSenseVoice:
    def __init__(
        self,
        model, # The funasr PyTorch model
        kwargs, # The model kwargs
        chunk_size: int = 10,
        padding: int = 8,
        beam_size: int = 3,
        contexts: List[str] = None,
        language: str = "zh",
        textnorm: bool = False,
        device: str = "cpu",
    ):
        if not STREAMING_COMPONENTS_AVAILABLE:
            raise ImportError("Please install online_fbank and asr_decoder for true streaming.")
            
        self.model = model
        self.device = device
        
        # language query
        lang_id = self.model.lid_dict.get(language, 0)
        language_tensor = torch.LongTensor([[lang_id]]).to(self.device)
        language_embed = self.model.embed(language_tensor).repeat(1, 1, 1)
        
        # text normalization query
        tn_id = self.model.textnorm_dict["withitn" if textnorm else "woitn"]
        textnorm_tensor = torch.LongTensor([[tn_id]]).to(self.device)
        textnorm_embed = self.model.embed(textnorm_tensor).repeat(1, 1, 1)
        
        # event and emotion query
        event_emo_embed = self.model.embed(torch.LongTensor([[1, 2]]).to(self.device)).repeat(1, 1, 1)
        
        self.query = torch.cat((language_embed, event_emo_embed, textnorm_embed), dim=1)
        
        # features
        cmvn = load_cmvn(kwargs["frontend_conf"]["cmvn_file"]).numpy()
        self.neg_mean, self.inv_stddev = cmvn[0, :], cmvn[1, :]
        self.fbank = OnlineFbank(window_type="hamming")
        
        # decoder
        self.tokenizer = kwargs["tokenizer"]
        bpe_model = kwargs["tokenizer_conf"]["bpemodel"]
        symbol_table = {}
        for i in range(self.tokenizer.get_vocab_size()):
            symbol_table[self.tokenizer.decode(i)] = i
            
        if beam_size > 1 and contexts is not None:
            self.beam_size = beam_size
            self.decoder = CTCDecoder(contexts, symbol_table, bpe_model)
        else:
            self.beam_size = 1
            self.decoder = CTCDecoder()

        self.chunk_size = chunk_size
        self.padding = padding
        self.cur_idx = -1
        self.caches_shape = (chunk_size + 2 * padding, kwargs["input_size"])
        self.caches = torch.zeros(self.caches_shape)
        self.zeros = np.zeros((1, kwargs["input_size"]), dtype=float)

    def reset(self):
        self.cur_idx = -1
        self.decoder.reset()
        self.fbank = OnlineFbank(window_type="hamming")
        self.caches = torch.zeros(self.caches_shape, device=self.device)

    def get_size(self):
        effective_size = self.cur_idx + 1 - self.padding
        if effective_size <= 0:
            return 0
        return effective_size % self.chunk_size or self.chunk_size

    def inference(self, speech):
        speech = speech[None, :, :]
        speech_lengths = torch.tensor([speech.shape[1]])
        speech = speech.to(self.device)
        speech_lengths = speech_lengths.to(self.device)
        speech = torch.cat((self.query, speech), dim=1)
        speech_lengths += 4
        encoder_out, _ = self.model.encoder(speech, speech_lengths)
        return self.model.ctc.log_softmax(encoder_out)[0, 4:]

    def decode(self, times, tokens):
        times_ms = []
        for step, token in zip(times, tokens):
            if len(self.tokenizer.decode(token).strip()) == 0:
                continue
            times_ms.append(step * 60)
        return times_ms, self.tokenizer.decode(tokens)

    def streaming_inference(self, audio, is_last):
        self.fbank.accept_waveform(audio, is_last)
        features = self.fbank.get_lfr_frames(
            neg_mean=self.neg_mean, inv_stddev=self.inv_stddev
        )
        if is_last and len(features) == 0:
            features = self.zeros
            
        for idx, feature in enumerate(torch.unbind(torch.tensor(features), dim=0)):
            is_last_chunk = is_last and idx == features.shape[0] - 1
            self.caches = torch.roll(self.caches, -1, dims=0)
            self.caches[-1, :] = feature
            self.cur_idx += 1
            cur_size = self.get_size()
            if cur_size != self.chunk_size and not is_last_chunk:
                continue
                
            probs = self.inference(self.caches)[self.padding :]
            if cur_size != self.chunk_size:
                probs = probs[self.chunk_size - cur_size :]
            if not is_last_chunk:
                probs = probs[: self.chunk_size]
                
            if self.beam_size > 1:
                res = self.decoder.ctc_prefix_beam_search(
                    probs, beam_size=self.beam_size, is_last=is_last_chunk
                )
                times_ms, text = self.decode(res["times"][0], res["tokens"][0])
            else:
                res = self.decoder.ctc_greedy_search(probs, is_last=is_last_chunk)
                times_ms, text = self.decode(res["times"], res["tokens"])
            yield {"timestamps": times_ms, "text": text}
