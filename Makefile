CONFIG ?= configs/pipeline.toml

.PHONY: audiobook

audiobook:
	uv run epub2audiobook run-auto \
		--config "$(CONFIG)" \
		--resume
