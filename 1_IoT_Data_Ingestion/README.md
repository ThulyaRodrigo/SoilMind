SoilMind · Module 1 — IoT & Edge-Level Real-Time Data Ingestion

Simulation notice: this folder contains simulated sensor data and a mock pipeline. It stands in for the real hardware and project code until they are available, and it can be deleted without affecting the main project.

What this module does

Every forecast in SoilMind depends on the readings underneath it. Module 1 is responsible for getting those readings from the field to the database reliably and clean, even in rural areas where the network drops out.

What happens, step by step
Field nodes sample. Each node measures soil values (moisture and temperature in the PP1 build) every 5 minutes and sends them onward.
Edge gateway checks the data. Before anything is stored, an anomaly filter runs on the gateway and applies these rules:
Out-of-range value: outside physical limits (e.g. pH 3.0–9.5).
Negative or impossible reading: values that cannot be below zero.
Rate-of-change spike: a jump larger than 6σ in one interval.
Flatline: 12 identical readings in a row (stuck sensor).
Cross-node deviation: more than 3σ away from the zone median.
Bad readings are either blocked (quarantined for officer review) or corrected (replaced by the rolling median of the previous 5 samples and tagged corrected:true, so Module 2 can exclude them from training).
Offline-first buffering. If the uplink fails, the gateway keeps readings in local storage (up to 14 days) and replays them in order once the connection returns, so no data is lost.
Transport. Readings are sent over MQTT with QoS 1, so a lost message is redelivered and duplicates are not written.
Backend ingest. The ingest service validates, enriches and stores each reading in the time-series store, which feeds the Module 2 forecast.
Dashboard visibility. The Sensor Health screen shows:
the node fleet (status, last seen, battery, signal, calibration drift);
the quality counters (accepted, corrected, blocked);
the quarantine list awaiting review;
the offline buffer over the last 24 hours;
a resilience indicator for the pipeline as a whole.
Sensor drift and recalibration. A probe that drifts past its tolerance (e.g. ±0.20 pH) is flagged. After recalibration against a reference solution, the stored offset is applied from the next sample onward.
Fault-injection self-check. A nightly test injects simulated faults into a copy of the pipeline (network drop, spoofed negative values, broker outage, power cycle mid-write, clock skew) and reports whether any data was lost or corrupted. Live field data is never touched.
Pipeline at a glance
Field nodes → Edge gateway (filter + offline buffer) → MQTT (QoS 1) → Ingest service → Time-series store → Module 2
Novelties this module demonstrates
Offline-first caching
Edge-level anomaly detection
A visible resilience indicator on the dashboard
Low-cost modular sensor architecture
Fault-injection–tested design
Scope note

The prototype screen shows 6 nodes, EC readings and a LoRaWAN uplink. The PP1 build is narrower: a single node with moisture and temperature that sends directly to the cloud. The pipeline logic above is the same in both.
