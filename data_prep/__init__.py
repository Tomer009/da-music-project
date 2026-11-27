"""Pre-pipeline data converters and canonical HDF5 storage schema.

Each converter turns an external raw dataset (e.g., GERES miniSEED + CSS3.0 CSVs)
into a single standardized raw HDF5 file without baking in DSP choices like
bandpass corners or short signal windows.
"""
