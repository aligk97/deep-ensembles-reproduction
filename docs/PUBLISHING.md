# Updating the public repository

Keep student IDs out of public documents. Retain only the English two-member PowerPoint in the presentation directory. The private course PDF is separate.

After document changes, inspect every rendered page and slide before running `python -B scripts/record_document_review.py --confirm-reviewed`. Update publication_files.txt when tracked paths change. Run the following from the root.

```bash
python -B scripts/validate_delivery.py --output docs/validation/delivery_validation.json
```

Review the diff and the validation result before publishing. The course submission receipt and oral defense are managed separately.
