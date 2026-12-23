-- Frozen: the schema created by the Phase 0 build (commit 27700f5). Do not update it
-- when the models change; test_migrations.py proves such databases still upgrade.
CREATE TABLE devices (
	id VARCHAR(64) NOT NULL,
	plot_id VARCHAR(32) NOT NULL,
	source VARCHAR(16) NOT NULL,
	label VARCHAR(120) NOT NULL,
	created_at DATETIME NOT NULL,
	PRIMARY KEY (id)
);
CREATE INDEX ix_devices_plot_id ON devices (plot_id);
CREATE TABLE rule_states (
	plot_id VARCHAR(32) NOT NULL,
	source VARCHAR(16) NOT NULL,
	rule VARCHAR(32) NOT NULL,
	count_trigger INTEGER NOT NULL,
	count_clear INTEGER NOT NULL,
	recent_trigger_ids TEXT,
	active_alert_id INTEGER,
	PRIMARY KEY (plot_id, source, rule)
);
CREATE TABLE alert_events (
	id INTEGER NOT NULL,
	plot_id VARCHAR(32) NOT NULL,
	source VARCHAR(16) NOT NULL,
	rule VARCHAR(32) NOT NULL,
	status VARCHAR(16) NOT NULL,
	raised_at DATETIME NOT NULL,
	resolved_at DATETIME,
	acknowledged_at DATETIME,
	metric VARCHAR(32) NOT NULL,
	threshold FLOAT NOT NULL,
	comparator VARCHAR(4) NOT NULL,
	unit VARCHAR(8) NOT NULL,
	consecutive_required INTEGER NOT NULL,
	trigger_reading_ids TEXT NOT NULL,
	trigger_values TEXT NOT NULL,
	message TEXT NOT NULL,
	PRIMARY KEY (id)
);
CREATE INDEX ix_alert_events_plot_id ON alert_events (plot_id);
CREATE TABLE sim_plots (
	plot_id VARCHAR(32) NOT NULL,
	scenario VARCHAR(32) NOT NULL,
	step INTEGER NOT NULL,
	session INTEGER NOT NULL,
	scenario_changed_at DATETIME NOT NULL,
	PRIMARY KEY (plot_id)
);
CREATE TABLE snapshots (
	id VARCHAR(36) NOT NULL,
	plot_id VARCHAR(32) NOT NULL,
	source VARCHAR(16) NOT NULL,
	taken_at DATETIME NOT NULL,
	payload TEXT NOT NULL,
	PRIMARY KEY (id)
);
CREATE TABLE readings (
	id INTEGER NOT NULL,
	plot_id VARCHAR(32) NOT NULL,
	device_id VARCHAR(64) NOT NULL,
	source VARCHAR(16) NOT NULL,
	event_id VARCHAR(128) NOT NULL,
	ts DATETIME NOT NULL,
	received_at DATETIME NOT NULL,
	temperature_c FLOAT,
	humidity_pct FLOAT,
	soil_moisture_pct FLOAT,
	scenario VARCHAR(32),
	PRIMARY KEY (id),
	CONSTRAINT uq_device_event UNIQUE (device_id, event_id),
	FOREIGN KEY(device_id) REFERENCES devices (id)
);
CREATE INDEX ix_readings_plot_id ON readings (plot_id);
CREATE INDEX ix_readings_source ON readings (source);
CREATE INDEX ix_readings_ts ON readings (ts);
CREATE TABLE scans (
	id VARCHAR(36) NOT NULL,
	created_at DATETIME NOT NULL,
	plot_id VARCHAR(32) NOT NULL,
	origin VARCHAR(16) NOT NULL,
	sample_id VARCHAR(64),
	label_revealed BOOLEAN NOT NULL,
	image_file VARCHAR(80) NOT NULL,
	image_sha256 VARCHAR(64) NOT NULL,
	width INTEGER NOT NULL,
	height INTEGER NOT NULL,
	crop_box TEXT NOT NULL,
	model_run_id VARCHAR(64) NOT NULL,
	model_version VARCHAR(80) NOT NULL,
	architecture VARCHAR(40) NOT NULL,
	profile VARCHAR(8) NOT NULL,
	labels TEXT NOT NULL,
	scores TEXT NOT NULL,
	predicted_label VARCHAR(40) NOT NULL,
	top_score FLOAT NOT NULL,
	review_status VARCHAR(16) NOT NULL,
	review_threshold FLOAT NOT NULL,
	inference_ms FLOAT NOT NULL,
	gradcam_file VARCHAR(80),
	gradcam_ms FLOAT,
	gradcam_meta TEXT,
	snapshot_id VARCHAR(36),
	PRIMARY KEY (id),
	FOREIGN KEY(snapshot_id) REFERENCES snapshots (id)
);
CREATE INDEX ix_scans_created_at ON scans (created_at);
CREATE INDEX ix_scans_plot_id ON scans (plot_id);
CREATE TABLE comparisons (
	id VARCHAR(36) NOT NULL,
	created_at DATETIME NOT NULL,
	scan_id VARCHAR(36) NOT NULL,
	before_snapshot_id VARCHAR(36) NOT NULL,
	after_snapshot_id VARCHAR(36) NOT NULL,
	before_recommendation TEXT NOT NULL,
	after_recommendation TEXT NOT NULL,
	PRIMARY KEY (id),
	FOREIGN KEY(scan_id) REFERENCES scans (id),
	FOREIGN KEY(before_snapshot_id) REFERENCES snapshots (id),
	FOREIGN KEY(after_snapshot_id) REFERENCES snapshots (id)
);
CREATE INDEX ix_comparisons_scan_id ON comparisons (scan_id);
