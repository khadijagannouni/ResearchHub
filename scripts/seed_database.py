"""Import the cleaned CiteULike-a catalog into PostgreSQL."""

from pathlib import Path
from time import perf_counter
import csv

import numpy as np
import pandas as pd

from sqlalchemy import select, func
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import SQLAlchemyError

from backend.app.db_session import SessionLocal
from backend.app.models import Publication, PublicationTopic


PROJECT_ROOT = Path(__file__).resolve().parents[1]

BATCH_SIZE = 500

csv.field_size_limit(10 * 1024 * 1024)


def clean_value(value):
    """Convert dataset values into PostgreSQL-compatible text."""

    if pd.isna(value):
        return ""

    text = str(value)

    # PostgreSQL does not permit embedded NUL characters.
    text = text.replace("\x00", " ")

    return text.strip()


def seed_database():

    start = perf_counter()

    print("Loading publication dataset...")

    papers = pd.read_csv(
        PROJECT_ROOT / "data/processed/papers.csv",
        dtype={"citeulike.id": "string"},
        engine="python"
    )

    taxonomy = pd.read_csv(
        PROJECT_ROOT / "artifacts/taxonomy/paper_taxonomy.csv"
    )

    papers = papers.sort_values("paper_id")

    np.testing.assert_array_equal(
        papers["paper_id"].to_numpy(),
        np.arange(len(papers))
    )

    assert len(papers) == 16980

    print("Publication identifiers validated.")

    taxonomy = taxonomy[
        ["paper_id", "domain", "topic"]
    ].drop_duplicates()

    if not taxonomy["paper_id"].between(
        0, len(papers) - 1
    ).all():

        raise ValueError(
            "Invalid taxonomy publication ID"
        )

    publication_records = []

    cleaned_fields = 0
    removed_nul_characters = 0

    print("Cleaning publication metadata...")

    text_columns = [
        "clean_title",
        "title",
        "clean_abstract",
        "citeulike.id"
    ]

    for _, row in papers.iterrows():

        for column in text_columns:

            value = row.get(column)

            if isinstance(value, str):

                count = value.count("\x00")

                if count > 0:

                    cleaned_fields += 1
                    removed_nul_characters += count

        title = (
            clean_value(row.get("clean_title"))
            or clean_value(row.get("title"))
            or "Untitled publication"
        )

        abstract = clean_value(
            row.get("clean_abstract")
        )

        citeulike_id = clean_value(
            row.get("citeulike.id")
        ) or None

        publication_records.append({
            "id": int(row["paper_id"]),
            "title": title,
            "abstract": abstract,
            "citeulike_id": citeulike_id,
            "source": "CiteULike-a"
        })

    topic_records = [
        {
            "publication_id": int(paper_id),
            "domain": clean_value(domain),
            "topic": clean_value(topic)
        }
        for paper_id, domain, topic in taxonomy.itertuples(
            index=False,
            name=None
        )
    ]

    # Verify that no NUL characters remain.
    for record in publication_records + topic_records:

        for value in record.values():

            if isinstance(value, str):

                assert "\x00" not in value

    assert len(publication_records) == 16980
    assert len(topic_records) == 19980

    print("Metadata cleaning completed.")
    print("Affected publication fields:", cleaned_fields)
    print("Removed NUL characters:", removed_nul_characters)
    print("Remaining NUL characters: 0")

    with SessionLocal.begin() as db:

        print("\nImporting publications...")

        for offset in range(
            0,
            len(publication_records),
            BATCH_SIZE
        ):

            batch = publication_records[
                offset:offset + BATCH_SIZE
            ]

            statement = insert(
                Publication
            ).values(batch)

            statement = statement.on_conflict_do_update(
                index_elements=["id"],
                set_={
                    "title": statement.excluded.title,
                    "abstract": statement.excluded.abstract,
                    "citeulike_id": statement.excluded.citeulike_id,
                    "source": statement.excluded.source
                }
            )

            db.execute(statement)

            completed = min(
                offset + BATCH_SIZE,
                len(publication_records)
            )

            print(
                f"\rPublications: "
                f"{completed}/{len(publication_records)}",
                end="",
                flush=True
            )

        print("\n\nImporting publication taxonomy...")

        for offset in range(
            0,
            len(topic_records),
            BATCH_SIZE
        ):

            batch = topic_records[
                offset:offset + BATCH_SIZE
            ]

            statement = insert(
                PublicationTopic
            ).values(batch).on_conflict_do_nothing()

            db.execute(statement)

            completed = min(
                offset + BATCH_SIZE,
                len(topic_records)
            )

            print(
                f"\rTaxonomy associations: "
                f"{completed}/{len(topic_records)}",
                end="",
                flush=True
            )

        print("\n\nValidating imported records...")

        publication_count = db.scalar(
            select(func.count()).select_from(
                Publication
            )
        )

        topic_count = db.scalar(
            select(func.count()).select_from(
                PublicationTopic
            )
        )

        classified_count = db.scalar(
            select(
                func.count(
                    func.distinct(
                        PublicationTopic.publication_id
                    )
                )
            )
        )

        database_ids = db.scalars(
            select(
                Publication.id
            ).order_by(
                Publication.id
            )
        ).all()

        np.testing.assert_array_equal(
            database_ids,
            papers["paper_id"].to_numpy()
        )

        stored_topics = set(
            db.execute(
                select(
                    PublicationTopic.publication_id,
                    PublicationTopic.domain,
                    PublicationTopic.topic
                )
            ).all()
        )

        expected_topics = {
            (
                record["publication_id"],
                record["domain"],
                record["topic"]
            )
            for record in topic_records
        }

        assert stored_topics == expected_topics

        assert publication_count == 16980
        assert topic_count == 19980
        assert classified_count == 9782

    print("\nRESEARCHHUB DATABASE IMPORT")
    print("=" * 60)

    print("Publications:", publication_count)

    print("Taxonomy associations:", topic_count)

    print("Classified publications:", classified_count)

    print(
        "Unclassified publications:",
        publication_count - classified_count
    )

    print("Publication alignment: PASSED")

    print("Taxonomy alignment: PASSED")

    print("Text compatibility: PASSED")

    print(
        "Import duration:",
        f"{perf_counter() - start:.2f} seconds"
    )

    print("\nDatabase seeded successfully.")


if __name__ == "__main__":

    try:

        seed_database()

    except SQLAlchemyError as error:

        raise SystemExit(
            f"Database import failed: "
            f"{getattr(error, 'orig', error)}"
        ) from None
