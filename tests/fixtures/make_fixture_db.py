"""Build a tiny Spider-like SQLite DB for tests: database/<db_id>/<db_id>.sqlite under a root folder."""

from __future__ import annotations

import os
import sqlite3

DB_ID = "shop"


def make_fixture_db(root: str, db_id: str = DB_ID) -> str:
    folder = os.path.join(root, "database", db_id)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{db_id}.sqlite")
    if os.path.exists(path):
        os.remove(path)
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE customer (id INTEGER PRIMARY KEY, name TEXT, city TEXT, age INTEGER);
        CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER REFERENCES customer(id),
                             amount REAL, item TEXT);
        INSERT INTO customer VALUES (1,'Alice','Paris',30),(2,'Bob','London',25),(3,'Cara','Paris',41),
                                    (4,'Dan','Berlin',35),(5,'Eve','London',28);
        INSERT INTO orders VALUES (1,1,10.5,'pen'),(2,1,20.0,'book'),(3,2,5.25,'pen'),(4,3,99.99,'lamp'),
                                  (5,4,15.0,'book'),(6,5,7.5,'pen');
        """
    )
    conn.commit()
    conn.close()
    return path


if __name__ == "__main__":
    import sys

    print(make_fixture_db(sys.argv[1] if len(sys.argv) > 1 else "."))
