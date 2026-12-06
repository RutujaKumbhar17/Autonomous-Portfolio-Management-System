# Autonomous Portfolio Management System
# `make run` needs only Python >= 3.12 (standard library). `make docker` needs only Docker.
PYTHON ?= python3
export PYTHONPATH := src

.PHONY: run quick simulate test docker docker-verify clean

run:            ## end-to-end evaluation -> out/report.{html,md,json}, out/trades_dev.csv
	$(PYTHON) -m apms run --out out

quick:          ## reduced suite (20 accounts, 2 unseen seeds, 3 stress scenarios)
	$(PYTHON) -m apms run --quick --out out-quick

simulate:       ## a single two-year simulation of the combined stress scenario
	$(PYTHON) -m apms simulate --seed 7 --scenario combined --out out/simulation.json

test:           ## requires: pip install --require-hashes -r requirements-dev.txt
	$(PYTHON) -m pytest

docker:         ## build the pinned image and run the evaluation, report written to ./out
	docker build -t apms .
	docker run --rm -v "$(CURDIR)/out:/srv/apms/out" apms

docker-verify:  ## build the test stage (fails the build if any test fails)
	docker build --target verify -t apms-verify .

clean:
	rm -rf out out-quick .hypothesis
