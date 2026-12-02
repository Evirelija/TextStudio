-- Схема локальной базы и справочники, одинаковые для исходного и собранного приложения.
-- При повторном запуске существующие записи и пользовательские настройки не затираются.
CREATE TABLE IF NOT EXISTS roles (
    code TEXT PRIMARY KEY,
    label TEXT NOT NULL UNIQUE
);

INSERT OR IGNORE INTO roles (code, label) VALUES
    ('admin', 'Администратор'), ('manager', 'Менеджер'), ('client', 'Клиент');

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
    display_name TEXT NOT NULL,
    email TEXT NOT NULL DEFAULT '',
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL REFERENCES roles(code),
    active INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1)),
    session_version INTEGER NOT NULL DEFAULT 1 CHECK (session_version > 0),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    last_login_at TEXT
);

CREATE TABLE IF NOT EXISTS preferences (
    user_id INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    theme TEXT NOT NULL DEFAULT 'light' CHECK (theme IN ('light', 'dark', 'system')),
    default_genre TEXT NOT NULL DEFAULT 'general',
    default_length INTEGER NOT NULL DEFAULT 95 CHECK (default_length BETWEEN 20 AND 300),
    default_temperature REAL NOT NULL DEFAULT 0.85 CHECK (default_temperature BETWEEN 0.2 AND 2),
    default_order INTEGER NOT NULL DEFAULT 3 CHECK (default_order BETWEEN 2 AND 5),
    default_top_k INTEGER NOT NULL DEFAULT 18 CHECK (default_top_k BETWEEN 1 AND 80)
);

CREATE TABLE IF NOT EXISTS projects (
    id INTEGER PRIMARY KEY,
    owner_id INTEGER NOT NULL REFERENCES users(id),
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'archived')),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE (owner_id, name)
);

CREATE TABLE IF NOT EXISTS templates (
    id INTEGER PRIMARY KEY,
    owner_id INTEGER NOT NULL REFERENCES users(id),
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    prompt TEXT NOT NULL,
    genre TEXT NOT NULL,
    shared INTEGER NOT NULL DEFAULT 0 CHECK (shared IN (0, 1)),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE (owner_id, name)
);

CREATE TABLE IF NOT EXISTS datasets (
    id INTEGER PRIMARY KEY,
    owner_id INTEGER NOT NULL REFERENCES users(id),
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE (owner_id, name)
);

CREATE TABLE IF NOT EXISTS dataset_documents (
    id INTEGER PRIMARY KEY,
    dataset_id INTEGER NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    content TEXT NOT NULL,
    character_count INTEGER NOT NULL CHECK (character_count > 0),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE (dataset_id, filename)
);

CREATE TABLE IF NOT EXISTS model_profiles (
    id INTEGER PRIMARY KEY,
    owner_id INTEGER NOT NULL REFERENCES users(id),
    name TEXT NOT NULL,
    genre TEXT NOT NULL,
    length INTEGER NOT NULL CHECK (length BETWEEN 20 AND 300),
    temperature REAL NOT NULL CHECK (temperature BETWEEN 0.2 AND 2),
    ngram_order INTEGER NOT NULL DEFAULT 3 CHECK (ngram_order BETWEEN 2 AND 5),
    top_k INTEGER NOT NULL DEFAULT 18 CHECK (top_k BETWEEN 1 AND 80),
    seed INTEGER CHECK (seed BETWEEN 0 AND 2147483647),
    description TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE (owner_id, name)
);

CREATE TABLE IF NOT EXISTS generations (
    -- Удалённый идентификатор остаётся зарезервированным для старых ссылок и форм.
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    owner_id INTEGER NOT NULL REFERENCES users(id),
    project_id INTEGER REFERENCES projects(id) ON DELETE SET NULL,
    template_id INTEGER REFERENCES templates(id) ON DELETE SET NULL,
    dataset_id INTEGER REFERENCES datasets(id) ON DELETE SET NULL,
    profile_id INTEGER REFERENCES model_profiles(id) ON DELETE SET NULL,
    title TEXT NOT NULL,
    prompt TEXT NOT NULL,
    content TEXT NOT NULL,
    genre TEXT NOT NULL,
    length INTEGER NOT NULL CHECK (length BETWEEN 20 AND 300),
    temperature REAL NOT NULL CHECK (temperature BETWEEN 0.2 AND 2),
    ngram_order INTEGER NOT NULL DEFAULT 3 CHECK (ngram_order BETWEEN 2 AND 5),
    top_k INTEGER NOT NULL DEFAULT 18 CHECK (top_k BETWEEN 1 AND 80),
    seed INTEGER CHECK (seed BETWEEN 0 AND 2147483647),
    model_name TEXT NOT NULL,
    elapsed_ms INTEGER NOT NULL DEFAULT 0 CHECK (elapsed_ms >= 0),
    notes TEXT NOT NULL DEFAULT '',
    score REAL CHECK (score BETWEEN 0 AND 100),
    word_count INTEGER NOT NULL DEFAULT 0 CHECK (word_count >= 0),
    sentence_count INTEGER NOT NULL DEFAULT 0 CHECK (sentence_count >= 0),
    metrics TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS generation_revisions (
    id INTEGER PRIMARY KEY,
    generation_id INTEGER NOT NULL REFERENCES generations(id) ON DELETE CASCADE,
    version INTEGER NOT NULL CHECK (version >= 1),
    editor_id INTEGER NOT NULL REFERENCES users(id),
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    score REAL CHECK (score BETWEEN 0 AND 100),
    word_count INTEGER NOT NULL DEFAULT 0 CHECK (word_count >= 0),
    sentence_count INTEGER NOT NULL DEFAULT 0 CHECK (sentence_count >= 0),
    metrics TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE (generation_id, version)
);

CREATE TABLE IF NOT EXISTS tags (
    id INTEGER PRIMARY KEY,
    owner_id INTEGER NOT NULL REFERENCES users(id),
    label TEXT NOT NULL,
    search_key TEXT NOT NULL,
    UNIQUE (owner_id, search_key)
);

CREATE TABLE IF NOT EXISTS generation_tags (
    generation_id INTEGER NOT NULL REFERENCES generations(id) ON DELETE CASCADE,
    tag_id INTEGER NOT NULL REFERENCES tags(id) ON DELETE CASCADE,
    PRIMARY KEY (generation_id, tag_id)
);

CREATE TABLE IF NOT EXISTS favorites (
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    generation_id INTEGER NOT NULL REFERENCES generations(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    PRIMARY KEY (user_id, generation_id)
);

CREATE TABLE IF NOT EXISTS exports (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id),
    generation_id INTEGER REFERENCES generations(id) ON DELETE SET NULL,
    generation_title TEXT NOT NULL DEFAULT '',
    format TEXT NOT NULL CHECK (format IN ('docx', 'xlsx', 'txt', 'csv', 'json')),
    filename TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS feedback (
    generation_id INTEGER NOT NULL REFERENCES generations(id) ON DELETE CASCADE,
    user_id INTEGER NOT NULL REFERENCES users(id),
    rating INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
    comment TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    PRIMARY KEY (generation_id, user_id)
);

CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY,
    actor_id INTEGER REFERENCES users(id) ON DELETE SET NULL,
    action TEXT NOT NULL,
    target_type TEXT NOT NULL,
    target_id INTEGER,
    details TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE TABLE IF NOT EXISTS evaluations (
    id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id),
    dataset_id INTEGER REFERENCES datasets(id) ON DELETE SET NULL,
    name TEXT NOT NULL,
    genre TEXT NOT NULL,
    model_name TEXT NOT NULL,
    ngram_order INTEGER NOT NULL CHECK (ngram_order BETWEEN 2 AND 5),
    top_k INTEGER NOT NULL CHECK (top_k BETWEEN 1 AND 80),
    metrics TEXT NOT NULL,
    elapsed_ms INTEGER NOT NULL DEFAULT 0 CHECK (elapsed_ms >= 0),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

CREATE INDEX IF NOT EXISTS generations_owner_recent ON generations(owner_id, updated_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS generations_project ON generations(project_id);
CREATE INDEX IF NOT EXISTS generations_template ON generations(template_id);
CREATE INDEX IF NOT EXISTS generations_dataset ON generations(dataset_id);
CREATE INDEX IF NOT EXISTS generations_profile ON generations(profile_id);
CREATE INDEX IF NOT EXISTS favorites_generation ON favorites(generation_id);
CREATE INDEX IF NOT EXISTS generation_tags_tag ON generation_tags(tag_id);
CREATE INDEX IF NOT EXISTS exports_user_recent ON exports(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS exports_generation ON exports(generation_id);
CREATE INDEX IF NOT EXISTS feedback_user ON feedback(user_id);
CREATE INDEX IF NOT EXISTS audit_recent ON audit_log(created_at DESC, id DESC);
CREATE INDEX IF NOT EXISTS evaluations_user_recent ON evaluations(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS evaluations_dataset ON evaluations(dataset_id);
PRAGMA user_version = 2;
