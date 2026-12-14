"""User-selected native precision; no automatic quantization or activation."""
from pathlib import Path


def open_native_store(path, snapshot_root, tokenizer=None, *, precision='f32',
                      search_threads=1, resident_max_bytes=512*1024**2,
                      projection_cache_kib=65536, oversample=4):
    """Keep f32 as default. Each explicit precision has its own snapshot folder.

    The caller builds the chosen snapshot and preloads before accepting traffic.
    Changing precision never rewrites original DB f32 vectors or deletes another
    precision's snapshot. Actual corpus quality must be measured after a switch.
    """
    if type(precision) is not str or precision not in ('f32','f16','i8'):
        raise ValueError("precision must explicitly be 'f32', 'f16' or 'i8'; no 'auto' mode")
    options={'search_threads':search_threads,'resident_max_bytes':resident_max_bytes,
             'projection_cache_kib':projection_cache_kib,'oversample':oversample}
    directory=Path(snapshot_root)/precision
    if precision=='f32':
        from .flat_native_store import RawFlatNativeHybridSqliteStore
        return RawFlatNativeHybridSqliteStore(path,directory,tokenizer=tokenizer,**options)
    from .quantized_flat_store import QuantizedFlatNativeHybridSqliteStore
    return QuantizedFlatNativeHybridSqliteStore(path,directory,tokenizer=tokenizer,
                                               storage_dtype=precision,**options)
