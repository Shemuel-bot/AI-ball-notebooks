"""Use standard PyArrow when present or the bundled Parquet-v1 reader when offline."""
def read_parquet(path, columns):
    try:
        import pyarrow.parquet as pq
    except ImportError:
        from _parquet_lite import read_parquet as fallback
        return fallback(path, columns)
    return pq.read_table(path, columns=columns).to_pydict()
