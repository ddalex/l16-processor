"""AutoResearcher: AI-directed experiment loop for pipeline optimization."""
from l16processor.research.snr_metric import SNRResult, measure_snr, find_flat_patches

__all__ = ["SNRResult", "measure_snr", "find_flat_patches"]
