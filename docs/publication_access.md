# Publication access and enrichment

The CiteULike-a catalog provides scientific publication
titles and abstracts, rather than complete article PDFs.

ResearchHub retrieves additional publication information
on demand using Europe PMC and Crossref.

Optional Unpaywall integration is enabled when the backend
environment contains RESEARCHHUB_CONTACT_EMAIL.

## Matching

External records must match the normalized publication
title exactly. Distinct records sharing a title are rejected
when encountered in the returned candidate set.

Title matching is conservative but cannot establish perfect
bibliographic identity in every case. The catalog does not
contain complete DOI, author and publication date metadata.

## Full-text access

ResearchHub links to publisher and repository records.

An in-app article text view is available for supported
Europe PMC article XML with an explicitly recognized
CC BY or CC0 license.

The article title and available DOI are checked again before
displaying retrieved text.

The reader is a text-oriented representation, not a faithful
PDF reproduction. Figures, mathematical notation, complex
table layout and supplementary files may be omitted or
simplified. The original publication remains linked.

Other articles must be read through their original providers.

No paywall circumvention or bulk article download is performed.

## Architecture

Metadata and article access remain separate from the trained
recommendation models and original CiteULike-a dataset.

Metadata is cached in memory for a bounded period.

External network failures are handled independently of
recommendations and the publication catalog.

Only public publication titles and identifiers are submitted
for metadata lookup.

## Endpoints

GET /api/publications/{paper_id}/access

GET /api/publications/{paper_id}/full-text

Both endpoints require authentication.

## Limitations

Full-text coverage depends on external providers, publisher
access and article licenses. It is not guaranteed for every
publication in the catalog.

Open-access discovery is broader when Unpaywall is configured.

The service has not established catalog-wide matching accuracy
or coverage. The automated tests use synthetic provider
responses rather than requiring live external services.
