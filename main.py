import csv

CSV_PATH = "shows.csv"


def load_shows(path=CSV_PATH):
    """Read the catalogue as a list of dictionaries."""
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check_shows(shows):
    """Raise ValueError if IDs repeat or a description is empty."""
    ids = [show["id"] for show in shows]
    if len(ids) != len(set(ids)):
        raise ValueError("Show IDs are not unique")
    empty = [show["id"] for show in shows if not show["description"].strip()]
    if empty:
        raise ValueError(f"Empty descriptions: {empty[:5]}")


def show_year(show):
    return show["premiered"][:4] if show["premiered"] else "Unknown"


def show_language(show):
    return show["language"] or "Unknown"


def main():
    print("Data: TVmaze (https://www.tvmaze.com), CC BY-SA 4.0")
    shows = load_shows()
    check_shows(shows)

    print(f"Rows: {len(shows)}")
    first = shows[0]
    print(f"First show: {first['title']}")
    print(first["description"])
    print()
    for show in shows[:10]:
        print(show["id"], show["title"])


if __name__ == "__main__":
    main()