# Public MIT Supercloud trace sample

The requested `dcc-data` S3 endpoint returned HTTP 403. The following public objects were downloaded anonymously from the official MIT Supercloud dataset mirror, bucket `mit-supercloud-dataset`, prefix `datacenter-challenge/202201/`:

- `mit-supercloud/datacenter-challenge/202201/gpu/0000/10047800340911-r4858666-n830961.csv` — one GPU time-series CSV, 8,219 records over about 15 minutes.
- `mit-supercloud/datacenter-challenge/202201/slurm-log.csv` — scheduler accounting table accompanying the public dataset.

The GPU CSV columns include `timestamp`, `gpu_index`, `utilization_gpu_pct`, `utilization_memory_pct`, `temperature_gpu`, `power_draw_W`, and `power_limit_W`. `timestamp` is Unix epoch seconds; the sample cadence is approximately 0.109 seconds. Power is in watts, utilization is in percent, temperature is in degrees Celsius, and the power limit is in watts. The GPU file name encodes job `10047800340911` and node `830961`; the loader extracts those identifiers without changing the source CSV.

The Slurm table includes `id_job`, `nodelist`, `time_submit`, `time_start`, and `time_end`; the time fields are Unix epoch seconds. It is retained as a separate raw source and is not merged into GPU telemetry because its job-level wait duration is not a per-window queue measurement.

Dataset source and documentation: <https://github.com/MIT-AI-Accelerator/MIT-Supercloud-Dataset>. Dataset paper: Samsi et al., *The MIT Supercloud Dataset*, IEEE HPEC 2021, DOI 10.1109/HPEC49654.2021.9622850.
