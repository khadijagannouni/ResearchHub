"""On-demand scientific publication metadata and licensed article access."""

from functools import lru_cache
from typing import Annotated
from urllib.parse import urlencode, quote, urlsplit
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import json
import logging
import os
import re
import time
import unicodedata
import xml.etree.ElementTree as ET

from fastapi import APIRouter, Depends, HTTPException, Path, Response
from sqlalchemy.orm import Session

from backend.app.auth import get_current_user
from backend.app.db_session import get_db
from backend.app.models import Publication, User


router = APIRouter(
    prefix="/api/publications",
    tags=["Publication Access"]
)

logger = logging.getLogger(__name__)

EUROPE_PMC = (
    "https://www.ebi.ac.uk/europepmc/webservices/rest"
)

CROSSREF = "https://api.crossref.org"

UNPAYWALL = "https://api.unpaywall.org"

TIMEOUT = 8

MAX_RESPONSE_BYTES = 6 * 1024 * 1024

PaperID = Annotated[int, Path(ge=0, le=2147483647)]


class ProviderError(Exception):
    """An external scientific provider could not be queried."""


def clean_text(value):

    if not isinstance(value, str):
        return ""

    value = value.replace("\x00", " ")

    return " ".join(value.split())


def normalize_title(value):
    """Conservative title normalization, without fuzzy matching."""

    value = unicodedata.normalize(
        "NFKC",
        clean_text(value)
    ).casefold()

    value = "".join(
        char if char.isalnum() or char in "+#" else " "
        for char in value
    )

    return " ".join(value.split())


def valid_doi(value):

    value = clean_text(value).lower()

    if not re.fullmatch(
        r"10\.\d{4,9}/[^\s]+",
        value
    ):
        return None

    if any(
        part in (".", "..")
        for part in value.split("/")
    ):
        return None

    return value


def safe_url(value):

    if not isinstance(value, str):
        return None

    if (
        len(value) > 4096
        or "\\" in value
        or any(ord(char) < 32 for char in value)
    ):
        return None

    try:
        parsed = urlsplit(value)

        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username
            or parsed.password
        ):
            return None

    except ValueError:
        return None

    return value


def doi_url(doi):

    if not doi:
        return None

    return "https://doi.org/" + quote(doi, safe="/")


def fetch_bytes(url, accept):

    email = os.getenv(
        "RESEARCHHUB_CONTACT_EMAIL",
        ""
    ).strip()

    agent = "ResearchHub/1.0 AcademicResearchProject"

    if email:
        agent += f" (mailto:{email})"

    request = Request(
        url,
        headers={
            "Accept": accept,
            "User-Agent": agent,
        }
    )

    try:

        with urlopen(
            request,
            timeout=TIMEOUT
        ) as response:

            content = response.read(
                MAX_RESPONSE_BYTES + 1
            )

        if len(content) > MAX_RESPONSE_BYTES:
            raise ProviderError(
                "External response exceeded size limit"
            )

        return content

    except HTTPError as exc:

        if exc.code == 404:
            return None

        raise ProviderError(
            f"Scientific provider returned HTTP {exc.code}"
        ) from exc

    except (OSError, ValueError) as exc:

        raise ProviderError(
            "Scientific provider could not be reached"
        ) from exc


def fetch_json(url, params=None):

    if params:
        url += "?" + urlencode(params)

    content = fetch_bytes(
        url,
        "application/json"
    )

    if content is None:
        return {}

    try:

        result = json.loads(content)

        if not isinstance(result, dict):
            raise ValueError("Unexpected JSON response")

        return result

    except (ValueError, UnicodeError) as exc:

        raise ProviderError(
            "Invalid scientific metadata response"
        ) from exc


def europe_pmc_search(title):

    query_title = clean_text(title)

    query_title = (
        query_title
        .replace('"', ' ')
        .replace("\\", " ")
    )

    response = fetch_json(
        f"{EUROPE_PMC}/search",
        {
            "query": f'TITLE:"{query_title[:700]}"',
            "format": "json",
            "resultType": "core",
            "pageSize": 25,
        }
    )

    return (
        response.get("resultList", {})
        .get("result", [])
    )


def crossref_search(title):

    params = {
        "query.bibliographic": title[:1000],
        "rows": 15,
    }

    email = os.getenv(
        "RESEARCHHUB_CONTACT_EMAIL",
        ""
    ).strip()

    if email:
        params["mailto"] = email

    response = fetch_json(
        f"{CROSSREF}/works",
        params
    )

    return response.get("message", {}).get(
        "items",
        []
    )


def select_exact_match(
    records,
    title,
    title_getter,
    identity_getter
):
    """Reject uncertain matches and distinct records with identical titles."""

    target = normalize_title(title)

    if not target:
        return "not_found", None

    matches = [
        record
        for record in records
        if (
            normalize_title(title_getter(record))
            == target
        )
    ]

    if not matches:
        return "not_found", None

    identities = {
        identity_getter(record)
        for record in matches
    }

    if None in identities:
        if len(matches) > 1:
            return "ambiguous", None

    if len(identities) > 1:
        return "ambiguous", None

    # Prefer the repository-backed copy when
    # several records represent the same DOI.
    matches.sort(
        key=lambda item: bool(item.get("pmcid")),
        reverse=True
    )

    return "matched", matches[0]


def empty_metadata(title, status):

    return {
        "status": status,
        "title": title,
        "authors": "",
        "year": None,
        "journal": None,
        "doi": None,
        "publisher_url": None,
        "repository_url": None,
        "free_full_text_url": None,
        "pdf_url": None,
        "pmcid": None,
        "reader_candidate": False,
        "license": None,
        "metadata_source": None,
        "match_method": None,
        "access_status": "unknown",
        "unpaywall_checked": False,
        "warnings": [],
    }


def europe_pmc_metadata(record, title):

    result = empty_metadata(
        title,
        "matched"
    )

    doi = valid_doi(record.get("doi"))

    pmcid = clean_text(
        record.get("pmcid")
    ).upper()

    if not re.fullmatch(r"PMC\d+", pmcid):
        pmcid = None

    journal_info = record.get(
        "journalInfo"
    ) or {}

    journal = journal_info.get(
        "journal"
    ) or {}

    year = clean_text(
        str(record.get("pubYear") or "")
    )

    is_open_access = (
        record.get("isOpenAccess") == "Y"
    )

    repository_url = (
        f"https://europepmc.org/articles/{pmcid}"
        if pmcid else None
    )

    result.update({
        "title": clean_text(record.get("title")) or title,
        "authors": clean_text(record.get("authorString")),
        "year": int(year) if year.isdigit() else None,
        "journal": (
            clean_text(journal.get("title"))
            or clean_text(record.get("journalTitle"))
            or None
        ),
        "doi": doi,
        "publisher_url": doi_url(doi),
        "repository_url": repository_url,
        "pmcid": pmcid,
        "reader_candidate": bool(pmcid and is_open_access),
        "license": clean_text(record.get("license")) or None,
        "metadata_source": "Europe PMC",
        "match_method": "exact_normalized_title",
    })

    links = (
        record.get("fullTextUrlList") or {}
    ).get("fullTextUrl", [])

    for link in links:

        url = safe_url(link.get("url"))

        availability = clean_text(
            link.get("availability")
        ).casefold()

        code = clean_text(
            link.get("availabilityCode")
        ).upper()

        free = (
            availability in ("free", "open access")
            or code in ("F", "OA")
        )

        if not url or not free:
            continue

        style = clean_text(
            link.get("documentStyle")
        ).casefold()

        if style == "pdf":

            if not result["pdf_url"]:
                result["pdf_url"] = url

        elif style == "html":

            if not result["free_full_text_url"]:
                result["free_full_text_url"] = url

    if is_open_access and repository_url:

        if not result["free_full_text_url"]:
            result["free_full_text_url"] = repository_url

    if (
        result["free_full_text_url"]
        or result["pdf_url"]
    ):

        result["access_status"] = "free_copy_found"

    return result


def first_string(values):

    if isinstance(values, list) and values:
        return clean_text(values[0])

    return ""


def crossref_metadata(record, title):

    result = empty_metadata(
        title,
        "matched"
    )

    authors = []

    for author in record.get("author", []):

        name = " ".join(
            part for part in [
                clean_text(author.get("given")),
                clean_text(author.get("family"))
            ]
            if part
        )

        if name:
            authors.append(name)

    year = None

    for field in [
        "published",
        "published-print",
        "published-online",
        "issued"
    ]:

        dates = (
            record.get(field) or {}
        ).get("date-parts", [])

        if dates and dates[0]:

            candidate = dates[0][0]

            if isinstance(candidate, int):

                year = candidate
                break

    doi = valid_doi(record.get("DOI"))

    result.update({
        "title": first_string(record.get("title")) or title,
        "authors": ", ".join(authors),
        "year": year,
        "journal": (
            first_string(record.get("container-title"))
            or None
        ),
        "doi": doi,
        "publisher_url": doi_url(doi),
        "metadata_source": "Crossref",
        "match_method": "exact_normalized_title",
    })

    return result


def enrich_with_unpaywall(result):

    email = os.getenv(
        "RESEARCHHUB_CONTACT_EMAIL",
        ""
    ).strip()

    if not email or not result["doi"]:
        return result

    try:

        response = fetch_json(
            f"{UNPAYWALL}/v2/"
            + quote(result["doi"], safe="/"),
            {"email": email}
        )

    except ProviderError:

        result["warnings"].append(
            "Additional open-access lookup was unavailable."
        )

        return result

    if valid_doi(response.get("doi")) != result["doi"]:
        return result

    result["unpaywall_checked"] = True

    location = response.get(
        "best_oa_location"
    ) or {}

    if response.get("is_oa") is True:

        landing_url = safe_url(
            location.get("url_for_landing_page")
        )

        pdf_url = safe_url(
            location.get("url_for_pdf")
        )

        if not result["free_full_text_url"]:
            result["free_full_text_url"] = landing_url

        if not result["pdf_url"]:
            result["pdf_url"] = pdf_url

    if (
        result["free_full_text_url"]
        or result["pdf_url"]
    ):
        result["access_status"] = "free_copy_found"

    return result


def resolve_publication(title):

    failed = False

    try:

        records = europe_pmc_search(title)

        status, record = select_exact_match(
            records,
            title,
            lambda item: item.get("title"),
            lambda item: (
                valid_doi(item.get("doi"))
                or item.get("pmcid")
                or item.get("id")
            )
        )

        if status == "ambiguous":

            return empty_metadata(
                title,
                status
            )

        if record is not None:

            return enrich_with_unpaywall(
                europe_pmc_metadata(record, title)
            )

    except ProviderError:

        failed = True

        logger.warning(
            "Europe PMC metadata lookup unavailable"
        )

    try:

        records = crossref_search(title)

        status, record = select_exact_match(
            records,
            title,
            lambda item: first_string(item.get("title")),
            lambda item: valid_doi(item.get("DOI"))
        )

        if status == "ambiguous":

            return empty_metadata(
                title,
                status
            )

        if record is not None:

            return enrich_with_unpaywall(
                crossref_metadata(record, title)
            )

    except ProviderError:

        failed = True

        logger.warning(
            "Crossref metadata lookup unavailable"
        )

    if failed:

        raise ProviderError(
            "Publication lookup is temporarily unavailable"
        )

    return empty_metadata(
        title,
        "not_found"
    )


@lru_cache(maxsize=512)
def cached_metadata(title, time_bucket):

    return resolve_publication(title)


def get_metadata(title):

    # Bounded in-memory caching for repeated requests.
    # No external metadata is written into ML artifacts.

    return cached_metadata(
        title,
        int(time.time() // 1800)
    )


# ==========================================
# LICENSE-AWARE ARTICLE TEXT READER
# ==========================================

def element_text(element):

    if element is None:
        return ""

    return clean_text(
        "".join(element.itertext())
    )


def allowed_license_url(url):

    try:
        parsed = urlsplit(url)
    except ValueError:
        return None

    if (
        parsed.scheme not in ("http", "https")
        or parsed.netloc != "creativecommons.org"
    ):
        return None

    path = parsed.path.rstrip("/")

    if re.fullmatch(
        r"/licenses/by/[1-4]\.0",
        path
    ):

        return (
            "https://creativecommons.org"
            + path + "/"
        )

    if path == "/publicdomain/zero/1.0":

        return (
            "https://creativecommons.org"
            + path + "/"
        )

    return None


def article_license(article_meta):

    licenses = article_meta.findall(
        "./permissions/license"
    )

    if not licenses:
        return None

    accepted = set()

    for license_element in licenses:

        urls = []

        for element in license_element.iter():

            for key, value in element.attrib.items():

                if key.split("}")[-1] == "href":
                    urls.append(value)

        permitted = {
            allowed_license_url(url)
            for url in urls
        } - {None}

        # Conservative policy: require explicit,
        # supported license URLs for each license.

        if len(permitted) != 1:
            return None

        accepted.update(permitted)

    if len(accepted) != 1:
        return None

    return next(iter(accepted))


def parse_article_xml(content, metadata):

    try:

        xml = content.decode("utf-8-sig")

        # Prevent custom XML entity declarations.
        # No arbitrary HTML or XML is sent to the browser.
        if re.search(
            r"<!ENTITY",
            xml,
            flags=re.IGNORECASE
        ):
            raise ProviderError(
                "Unsupported XML entity declaration"
            )

        root = ET.fromstring(xml)

    except (ET.ParseError, UnicodeError) as exc:

        raise ProviderError(
            "Article XML could not be parsed"
        ) from exc

    for element in root.iter():

        element.tag = element.tag.split("}")[-1]

    article = (
        root if root.tag == "article"
        else root.find("./article")
    )

    if article is None:
        return None

    article_meta = article.find(
        "./front/article-meta"
    )

    if article_meta is None:
        return None

    actual_title = element_text(
        article_meta.find(
            "./title-group/article-title"
        )
    )

    if (
        normalize_title(actual_title)
        != normalize_title(metadata["title"])
    ):
        return None

    article_dois = [
        valid_doi(element_text(item))
        for item in article_meta.findall("article-id")
        if item.get("pub-id-type") == "doi"
    ]

    if (
        metadata.get("doi")
        and metadata["doi"] not in article_dois
    ):
        return None

    license_url = article_license(
        article_meta
    )

    if not license_url:
        return None

    body = article.find("./body")

    if body is None:
        return None

    blocks = []

    def append(kind, text):

        if text:

            blocks.append({
                "kind": kind,
                "text": text,
            })

    def walk(element):

        tag = element.tag

        if tag == "title":

            append(
                "heading",
                element_text(element)
            )

            return

        if tag in (
            "p",
            "list-item",
            "ref",
            "disp-formula",
            "verse-group"
        ):

            append(
                "paragraph",
                element_text(element)
            )

            return

        if tag == "fig":

            caption = element.find("caption")

            label = element_text(
                element.find("label")
            )

            append(
                "caption",
                clean_text(
                    label + " " + element_text(caption)
                )
            )

            return

        if tag == "table-wrap":

            append(
                "caption",
                element_text(element.find("caption"))
            )

            for row in element.findall(".//tr"):

                values = [
                    element_text(cell)
                    for cell in row
                    if cell.tag in ("td", "th")
                ]

                append(
                    "table_row",
                    " | ".join(values)
                )

            return

        if tag in (
            "graphic",
            "inline-graphic",
            "media",
            "supplementary-material"
        ):

            return

        for child in element:

            walk(child)

    walk(body)

    body_block_count = len(blocks)

    if body_block_count == 0:
        return None

    back = article.find("./back")

    if back is not None:
        walk(back)

    attribution = element_text(
        article_meta.find("./permissions")
    )

    return {
        "status": "available",
        "title": actual_title,
        "authors": metadata["authors"],
        "journal": metadata["journal"],
        "year": metadata["year"],
        "doi": metadata["doi"],
        "license_url": license_url,
        "attribution": attribution,
        "source_url": metadata["repository_url"],
        "blocks": blocks,
        "format": "article_text",
        "notice": (
            "Text extracted from the licensed article XML. "
            "Figures, mathematical notation, table layout "
            "and supplementary files may differ from the "
            "original publication. Use the original article "
            "for its complete published presentation."
        ),
    }


def retrieve_article_text(metadata):

    pmcid = metadata.get("pmcid")

    if (
        not metadata.get("reader_candidate")
        or not pmcid
        or not re.fullmatch(r"PMC\d+", pmcid)
    ):

        return {
            "status": "unavailable",
            "reason": (
                "An in-app licensed text version "
                "is not available for this publication."
            )
        }

    content = fetch_bytes(
        f"{EUROPE_PMC}/{pmcid}/fullTextXML",
        "application/xml"
    )

    if content:

        article = parse_article_xml(
            content,
            metadata
        )

        if article is not None:
            return article

    return {
        "status": "unavailable",
        "reason": (
            "The article text could not be retrieved "
            "with a supported redistribution license. "
            "Please use the original or repository link."
        )
    }


# ==========================================
# AUTHENTICATED APPLICATION ENDPOINTS
# ==========================================

def load_publication_title(db, paper_id):

    paper = db.get(
        Publication,
        paper_id
    )

    if paper is None:

        raise HTTPException(
            status_code=404,
            detail="Publication not found"
        )

    title = clean_text(paper.title)

    # Release the transaction before making
    # external network requests.

    db.commit()

    return title


@router.get("/{paper_id}/access")
def publication_access(
    paper_id: PaperID,
    response: Response,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):

    response.headers["Cache-Control"] = "no-store"

    title = load_publication_title(
        db,
        paper_id
    )

    try:

        return get_metadata(title)

    except ProviderError:

        raise HTTPException(
            status_code=503,
            detail=(
                "Scientific publication services are "
                "temporarily unavailable. Please retry."
            )
        ) from None


@router.get("/{paper_id}/full-text")
def publication_full_text(
    paper_id: PaperID,
    response: Response,
    user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):

    response.headers["Cache-Control"] = "no-store"

    title = load_publication_title(
        db,
        paper_id
    )

    try:

        metadata = get_metadata(title)

        return retrieve_article_text(metadata)

    except ProviderError:

        raise HTTPException(
            status_code=503,
            detail=(
                "The article text service is temporarily "
                "unavailable. Please use an external link "
                "or try again later."
            )
        ) from None
