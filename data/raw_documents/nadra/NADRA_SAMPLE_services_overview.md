# SAMPLE DOCUMENT - FOR PIPELINE TESTING ONLY - NOT AN OFFICIAL DOCUMENT

> **IMPORTANT NOTICE:** This is a hand-written SAMPLE file included so the
> RAG pipeline can be tested end-to-end before your group collects the real
> NADRA pages (nadra.gov.pk blocks automated downloads, so the collector
> script cannot fetch them). Replace this file with the real official page
> (see DATA_COLLECTION_GUIDE.md, section NADRA), then re-run
> `python scripts/build_index.py --incremental` and update
> `data/test_questions.json` if needed. Everything below must be verified
> against https://www.nadra.gov.pk before you rely on it in the report.

# NADRA Services Overview (sample content)

The National Database and Registration Authority (NADRA) issues identity
documents to Pakistani citizens, including:

- **Smart National Identity Card (SNIC)** - the standard adult identity
  card, replacing the older laminated CNIC. A first SNIC can be applied
  for at a NADRA Registration Centre (NRC) or through the "Pak-ID" mobile
  application / Pak Identity online portal.
- **Modification of CNIC data** - changes of name, address, photo or
  marital status require an application with supporting documents (for
  example an educational certificate for a name change or a rent
  agreement/utility bill for an address change).
- **Child Registration Certificate (CRC / B-Form)** - issued for children
  of CNIC holders; parents apply at an NRC with the child's birth
  certificate and parents' CNICs.
- **Services for overseas Pakistanis** - NADRA offers online card
  renewal, modification and cancellation services through the Pak Identity
  portal (id.nadra.gov.pk) with home delivery.
- **Processing categories** - NADRA card applications typically offer
  normal, urgent and executive processing categories with different fees
  and delivery times. The exact fee for each category changes over time;
  the official fee must be taken from the NADRA website or an NRC notice
  board (widely reported 2025 figures: normal Rs 750, urgent Rs 1,500,
  executive Rs 2,500 for a new Smart CNIC - VERIFY before use).

Application steps for a new SNIC (typical):

1. Take your token at the NRC (or open the Pak-ID app).
2. Your live photo is taken and your fingerprints are recorded.
3. A form with your personal and family data is generated; check every
   field carefully before signing.
4. Provide required supporting documents (existing CNIC/CRC of a family
   member, educational documents if needed).
5. Pay the fee for your chosen processing category at the counter or
   through the mobile app.
6. Track your application and collect the card, or receive it by courier.

Source that must replace this sample:
- Official website: https://www.nadra.gov.pk
- Online portal for overseas Pakistanis: https://id.nadra.gov.pk
