PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS cases (
  id TEXT PRIMARY KEY NOT NULL,
  version INTEGER NOT NULL CHECK(version >= 1),
  state TEXT NOT NULL CHECK(state IN ('draft','ready','review','confirmed')),
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS retellings (
  case_id TEXT NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
  slot INTEGER NOT NULL CHECK(slot IN (0,40,240,2880)),
  elapsed INTEGER NOT NULL CHECK(elapsed >= 0),
  body TEXT NOT NULL,
  PRIMARY KEY(case_id,slot)
);
CREATE TABLE IF NOT EXISTS analyses (
  case_id TEXT PRIMARY KEY NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
  profile TEXT NOT NULL CHECK(profile IN ('rules','e5')),
  engine TEXT NOT NULL,
  payload TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
  case_id TEXT NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
  version INTEGER NOT NULL,
  action TEXT NOT NULL,
  changes TEXT NOT NULL,
  recorded_at TEXT NOT NULL,
  PRIMARY KEY(case_id,version)
);
CREATE TABLE IF NOT EXISTS reports (
  case_id TEXT PRIMARY KEY NOT NULL REFERENCES cases(id) ON DELETE CASCADE,
  payload TEXT NOT NULL
);
PRAGMA user_version=1;
