import csv
import sys
from rapidfuzz import fuzz, process, utils

CSV_PATH = "shows.csv"
MAX_FAVOURITES = 3
DATA_CREDIT = "Data: TVmaze (https://www.tvmaze.com), CC BY-SA 4.0"


# ---------- Catalogue ----------

def load_shows(path=CSV_PATH):
    """Read the catalogue as a list of dictionaries."""
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check_shows(shows):
    """Raise ValueError if the catalogue is empty, IDs repeat or a description is empty."""
    if not shows:
        raise ValueError("the catalogue is empty")
    ids = [show["id"] for show in shows]
    if len(ids) != len(set(ids)):
        raise ValueError("show IDs are not unique")
    empty = [show["id"] for show in shows if not (show["description"] or "").strip()]
    if empty:
        raise ValueError(f"empty descriptions: {empty[:5]}")


def show_year(show):
    premiered = show.get("premiered") or ""
    return premiered[:4] if premiered else "Unknown"


def show_language(show):
    return show.get("language") or "Unknown"


def describe_show(show):
    """Return the ID, title, year, language and description as display text."""
    return (
        f"{show['id']} | {show['title']} | {show_year(show)} | {show_language(show)}\n"
        f"  {show['description']}"
    )


def format_selection(show_ids, shows_by_id):
    return ", ".join(f"{show_id} ({shows_by_id[show_id]['title']})" for show_id in show_ids)

# ---------- Title search ----------

def search_titles(query, shows, limit=3):
    """Return ("exact", rows) for exact title matches, else ("fuzzy", up to `limit` rows)."""
    wanted = query.strip().lower()
    exact = [show for show in shows if show["title"].strip().lower() == wanted]
    if exact:
        return "exact", exact

    titles = [show["title"] for show in shows]
    results = process.extract(
        query, titles, scorer=fuzz.WRatio, processor=utils.default_process, limit=limit
    )
    # Each result is (title, score, index); the index keeps duplicate titles apart.
    return "fuzzy", [shows[index] for _, _, index in results]


def choose_from_matches(query, shows):
    """Show title matches and return the chosen ID, or None on cancel or no matches."""
    kind, matches = search_titles(query, shows)
    if not matches:
        print("No matches found")
        return None

    print("Matching shows:" if kind == "exact" else "Suggested shows:")
    for show in matches:
        print(describe_show(show))

    listed_ids = {show["id"] for show in matches}
    while True:
        answer = input("Choose a listed ID or cancel: ").strip().lower()
        if answer == "cancel":
            return None
        if answer in listed_ids:
            return answer
        print("Please choose a listed ID")

# ---------- Favourite selection ----------

def add_show(selected, show_id, shows_by_id):
    """Print the show and add it to the selection unless it is already there."""
    print(describe_show(shows_by_id[show_id]))
    if show_id in selected:
        print("Already selected")
        return
    selected.append(show_id)
    print(f"Added: {show_id} ({shows_by_id[show_id]['title']})")
    print(f"Selected: {format_selection(selected, shows_by_id)} ({len(selected)}/{MAX_FAVOURITES})")


def choose_favourites(shows_by_id, current):
    """Build a new selection. Return it on done, or the current favourites on cancel."""
    print("Choose 1 to 3 shows. Type done to use this selection "
          "or cancel to keep your current favourites.")
    selected = []
    while True:
        text = input("Show ID or title: ").strip()
        command = text.lower()

        if len(selected) == MAX_FAVOURITES and command not in ("done", "cancel"):
            print("You have selected 3 shows. Type done or cancel.")
            continue

        if command == "done":
            if not selected:
                print("Choose at least one show")
                continue
            print(f"Favourites saved for this session: {format_selection(selected, shows_by_id)}")
            return selected

        if command == "cancel":
            print("Selection cancelled")
            return current

        if not text:
            print("Enter a show ID, title, done or cancel")
            continue

        if command in shows_by_id:
            add_show(selected, command, shows_by_id)
        elif command.startswith("tvmaze-"):
            print("Unknown show ID")
        else:
            chosen_id = choose_from_matches(text, list(shows_by_id.values()))
            if chosen_id is not None:
                add_show(selected, chosen_id, shows_by_id)

# ---------- Menu ----------

def print_menu(favourites, shows_by_id):
    print()
    if favourites:
        print(f"Favourites: {format_selection(favourites, shows_by_id)}")
    else:
        print("Favourites: none")
    print("1. Choose favourites")
    print("2. Recommend with NumPy and FAISS")
    print("3. Invent a show")
    print("4. Exit")


def main():
    print("ShowSuggester Remix")
    print(DATA_CREDIT)
    try:
        shows = load_shows()
        check_shows(shows)
    except (OSError, ValueError, KeyError, csv.Error) as error:
        print(f"Cannot load catalogue: {error}")
        sys.exit(1)
    print(f"Loaded {len(shows)} shows.")

    shows_by_id = {show["id"]: show for show in shows}
    favourites = []

    while True:
        print_menu(favourites, shows_by_id)
        choice = input("Choice: ").strip()
        if choice == "1":
            favourites = choose_favourites(shows_by_id, favourites)
        elif choice in ("2", "3"):
            if not favourites:
                print("Choose favourites first using option 1")
            else:
                print("Not implemented yet")
        elif choice == "4":
            print("Goodbye!")
            break
        else:
            print("Please choose 1 to 4")


if __name__ == "__main__":
    main()