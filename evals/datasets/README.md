# Evaluation question sets

`grounded-rag eval build-dataset` writes three files here from the CUAD subset that `scripts/fetch_cuad.py` downloads:

- `contracts.json`: the selected contracts with their readable titles, access labels, splits and a checksum of each contract text.
- `dev.jsonl`: questions about the development contracts, for tuning.
- `test.jsonl`: questions about the test contracts, for the final numbers.

The files hold questions and short annotated spans quoted from CUAD, which is licensed under CC BY 4.0. The contract texts themselves are not committed. See `docs/evaluation.md` for attribution.
