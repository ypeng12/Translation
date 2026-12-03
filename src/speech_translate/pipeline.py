from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np

from .audio import AudioBuffer, normalize_audio, recorded_chunks
from .config import Config, validate_language
from .text import SentenceBuffer, TextProcessor

STRATEGIES = {"pause", "fixed", "punct"}


@dataclass
class SegmentResult:
    raw_english: str
    english: str
    translation: str
    language: str
    audio_seconds: float
    asr_seconds: float
    processing_seconds: float
    translation_seconds: float

    @property
    def compute_seconds(self):
        return self.asr_seconds + self.processing_seconds + self.translation_seconds

    @property
    def rtf(self):
        return self.compute_seconds / self.audio_seconds if self.audio_seconds else None

    def to_dict(self):
        return {**asdict(self), "compute_seconds": self.compute_seconds, "rtf": self.rtf}


class TranslationPipeline:
    def __init__(self, models, config=None, processor=None):
        self.models = models
        self.config = config or Config()
        self.processor = processor or TextProcessor()

    def buffer(self, strategy="pause"):
        # "punct" cuts audio at pauses like "pause" and then holds the raw transcript
        # until a sentence ends (see sentences()).
        audio_strategy = "pause" if strategy == "punct" else strategy
        return AudioBuffer(self.models, self.config.sample_rate,
                           self.config.max_segment_seconds, self.config.pause_seconds, audio_strategy)

    def sentences(self, audio, sentence_buffer, language="es", clean=True, final=False):
        """Punctuation-based chunking: translate whole sentences, not audio windows.

        ASR text from one audio chunk goes into a SentenceBuffer; only completed
        sentences are cleaned and translated. A sentence that spans several chunks
        is emitted with the chunk that finishes it. Audio and ASR seconds are
        attributed to the first sentence emitted from that chunk.
        """
        validate_language(language)
        start = perf_counter()
        raw = self.models.transcribe(audio) if len(audio) else ""
        asr_seconds = perf_counter() - start
        seconds = len(audio) / self.config.sample_rate
        results = []
        for sentence in sentence_buffer.push(raw, final=final):
            result = self.segment_text(sentence, language, clean)
            if not results:
                result.audio_seconds, result.asr_seconds = seconds, asr_seconds
            results.append(result)
        return [r for r in results if r.english]

    def segment_text(self, raw, language="es", clean=True):
        start = perf_counter()
        english = self.processor.process(raw) if clean else raw
        text_end = perf_counter()
        translation = self.models.translate(english, language) if english else ""
        end = perf_counter()
        return SegmentResult(raw, english, translation, language, 0.0, 0.0,
                             text_end - start, end - text_end)

    def segment(self, audio, language="es", clean=True):
        validate_language(language)
        start = perf_counter()
        raw = self.models.transcribe(audio)
        asr_end = perf_counter()
        english = self.processor.process(raw) if clean else raw
        text_end = perf_counter()
        translation = self.models.translate(english, language) if english else ""
        end = perf_counter()
        return SegmentResult(raw, english, translation, language,
                             len(audio) / self.config.sample_rate,
                             asr_end - start, text_end - asr_end, end - text_end)

    def audio(self, samples, sample_rate, language="es", clean=True, strategy="pause"):
        validate_language(language)
        if strategy not in STRATEGIES:
            raise ValueError("Strategy must be pause, fixed or punct")
        audio = normalize_audio(samples, sample_rate, self.config.sample_rate)
        if strategy in {"pause", "punct"}:
            chunks = recorded_chunks(audio, self.models, self.config.sample_rate,
                                     self.config.recording_window_seconds, self.config.pause_seconds)
        else:
            chunks = self.buffer(strategy).push(audio, final=True)
        if strategy == "punct":
            sentence_buffer, results = SentenceBuffer(), []
            for chunk in chunks:
                results += self.sentences(chunk, sentence_buffer, language, clean)
            return results + self.sentences(np.empty(0, dtype=np.float32), sentence_buffer, language, clean, final=True)
        return [self.segment(chunk, language, clean) for chunk in chunks]
