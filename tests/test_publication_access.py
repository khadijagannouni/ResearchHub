"""Publication matching, access policy and XML parsing tests."""

import pytest

from fastapi.testclient import TestClient

from backend.app.main import app

from backend.app import publication_access as access


def test_normalized_title():

    assert access.normalize_title(
        "  Scientific   Research: Methods."
    ) == access.normalize_title(
        "scientific research methods"
    )

    assert access.normalize_title(
        "Programming in C++"
    ) != access.normalize_title(
        "Programming in C"
    )


def test_exact_matching():

    records = [
        {
            "title": "Different scientific article",
            "doi": "10.1234/different"
        },
        {
            "title": "Scientific research methods.",
            "doi": "10.1234/exact"
        }
    ]

    status, record = access.select_exact_match(
        records,
        "Scientific research methods",
        lambda item: item["title"],
        lambda item: item["doi"]
    )

    assert status == "matched"

    assert record["doi"] == "10.1234/exact"


def test_ambiguous_title_rejected():

    records = [
        {
            "title": "Same title",
            "doi": "10.1234/first"
        },
        {
            "title": "Same title",
            "doi": "10.1234/second"
        }
    ]

    status, record = access.select_exact_match(
        records,
        "Same title",
        lambda item: item["title"],
        lambda item: item["doi"]
    )

    assert status == "ambiguous"

    assert record is None


def test_unmatched_publication():

    status, record = access.select_exact_match(
        [{"title": "Different title"}],
        "Original title",
        lambda item: item["title"],
        lambda item: "identifier"
    )

    assert status == "not_found"

    assert record is None


def test_url_validation():

    assert access.safe_url(
        "https://example.org/paper.pdf"
    ) is not None

    for url in [
        "javascript:alert(1)",
        "data:text/html,unsafe",
        "file:///private/file",
        "http://example.org",
        "https://user:password@example.org"
    ]:

        assert access.safe_url(url) is None


def test_crossref_fallback(monkeypatch):

    monkeypatch.delenv(
        "RESEARCHHUB_CONTACT_EMAIL",
        raising=False
    )

    monkeypatch.setattr(
        access,
        "europe_pmc_search",
        lambda title: []
    )

    monkeypatch.setattr(
        access,
        "crossref_search",
        lambda title: [{
            "title": ["Research article"],
            "DOI": "10.1234/test",
            "author": [
                {"given": "Jane", "family": "Researcher"}
            ],
            "published": {
                "date-parts": [[2020]]
            },
            "container-title": ["Scientific Journal"]
        }]
    )

    result = access.resolve_publication(
        "Research article"
    )

    assert result["status"] == "matched"
    assert result["metadata_source"] == "Crossref"
    assert result["authors"] == "Jane Researcher"
    assert result["year"] == 2020
    assert result["doi"] == "10.1234/test"
    assert result["reader_candidate"] is False
    assert result["access_status"] == "unknown"


def test_provider_failure(monkeypatch):

    def failure(title):

        raise access.ProviderError(
            "Test provider failure"
        )

    monkeypatch.setattr(
        access,
        "europe_pmc_search",
        failure
    )

    monkeypatch.setattr(
        access,
        "crossref_search",
        failure
    )

    with pytest.raises(access.ProviderError):

        access.resolve_publication(
            "Research article"
        )


def example_xml(license_url):

    return f"""
    <article xmlns:xlink="http://www.w3.org/1999/xlink">
      <front>
        <article-meta>
          <article-id pub-id-type="doi">10.1234/test</article-id>
          <title-group>
            <article-title>Research article</article-title>
          </title-group>
          <permissions>
            <license xlink:href="{license_url}">
              <license-p>Example license statement</license-p>
            </license>
          </permissions>
        </article-meta>
      </front>
      <body>
        <sec>
          <title>Methods</title>
          <p>Actual example methods paragraph.</p>
        </sec>
        <sec>
          <title>Results</title>
          <p>Actual example results paragraph.</p>
        </sec>
      </body>
      <back>
        <ref-list>
          <title>References</title>
          <ref>Example citation.</ref>
        </ref-list>
      </back>
    </article>
    """.encode("utf-8")


def example_metadata():

    return {
        "title": "Research article",
        "authors": "Jane Researcher",
        "year": 2020,
        "journal": "Scientific Journal",
        "doi": "10.1234/test",
        "repository_url": "https://example.org/article"
    }


def test_licensed_article_reader():

    result = access.parse_article_xml(
        example_xml(
            "https://creativecommons.org/licenses/by/4.0/"
        ),
        example_metadata()
    )

    assert result["status"] == "available"

    contents = [
        block["text"]
        for block in result["blocks"]
    ]

    assert "Methods" in contents
    assert "Results" in contents
    assert "References" in contents

    assert (
        "Actual example methods paragraph."
        in contents
    )


def test_unsupported_license_rejected():

    result = access.parse_article_xml(
        example_xml(
            "https://creativecommons.org/licenses/by-nc-nd/4.0/"
        ),
        example_metadata()
    )

    assert result is None


def test_incorrect_article_rejected():

    metadata = example_metadata()

    metadata["title"] = "Unrelated article"

    result = access.parse_article_xml(
        example_xml(
            "https://creativecommons.org/licenses/by/4.0/"
        ),
        metadata
    )

    assert result is None


def test_xml_entity_declaration_rejected():

    xml = b"""
    <!DOCTYPE article [
      <!ENTITY example "invalid">
    ]>
    <article>&example;</article>
    """

    with pytest.raises(access.ProviderError):

        access.parse_article_xml(
            xml,
            example_metadata()
        )


def test_access_requires_authentication():

    with TestClient(app) as client:

        assert client.get(
            "/api/publications/0/access"
        ).status_code == 401

        assert client.get(
            "/api/publications/0/full-text"
        ).status_code == 401
