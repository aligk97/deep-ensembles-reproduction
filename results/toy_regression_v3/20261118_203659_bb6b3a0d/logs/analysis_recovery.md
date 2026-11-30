### Initial analysis attempt

The first postprocessing attempt stopped on a duplicate moment-matched coverage key. The traceback is retained in failures.jsonl. The corrected analysis verifies equality for shared fields before merging, with a regression test for both agreement and mismatch. The V3 training configuration and checkpoints were reused byte for byte.
