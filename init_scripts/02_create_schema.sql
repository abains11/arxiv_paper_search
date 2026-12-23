CREATE TABLE IF NOT EXISTS papers (
    id SERIAL PRIMARY KEY,
    arxiv_id VARCHAR(50) UNIQUE NOT NULL,
    title TEXT NOT NULL,
    abstract TEXT,
    authors TEXT[],
    categories TEXT[],
    primary_category VARCHAR(50),
    published_date DATE,
    updated_date DATE,
    pdf_url TEXT,
    comment TEXT,
    journal_ref TEXT,
    doi VARCHAR(100),
    pdf_downloaded BOOLEAN DEFAULT FALSE,
    pdf_processed BOOLEAN DEFAULT FALSE,
    embedding_generated BOOLEAN DEFAULT FALSE,
    processing_error TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
ALTER TABLE papers ADD COLUMN IF NOT EXISTS pdf_downloaded BOOLEAN DEFAULT FALSE;
ALTER TABLE papers ADD COLUMN IF NOT EXISTS pdf_processed BOOLEAN DEFAULT FALSE;
ALTER TABLE papers ADD COLUMN IF NOT EXISTS embedding_generated BOOLEAN DEFAULT FALSE;
ALTER TABLE papers ADD COLUMN IF NOT EXISTS processing_error TEXT;
ALTER TABLE papers ADD COLUMN IF NOT EXISTS created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP;
ALTER TABLE papers ADD COLUMN IF NOT EXISTS updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP;

CREATE TABLE IF NOT EXISTS authors (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    normalized_name TEXT,
    affiliation TEXT,
    orcid VARCHAR(50),
    email VARCHAR(255),
    UNIQUE (normalized_name)
);
ALTER TABLE authors ADD COLUMN IF NOT EXISTS normalized_name TEXT;
ALTER TABLE authors ADD COLUMN IF NOT EXISTS affiliation TEXT;
ALTER TABLE authors ADD COLUMN IF NOT EXISTS orcid VARCHAR(50);
ALTER TABLE authors ADD COLUMN IF NOT EXISTS email VARCHAR(255);

CREATE TABLE IF NOT EXISTS paper_authors (
    paper_id INTEGER REFERENCES papers(id) ON DELETE CASCADE,
    author_id INTEGER REFERENCES authors(id) ON DELETE CASCADE,
    author_position INTEGER,
    is_corresponding BOOLEAN DEFAULT FALSE,
    PRIMARY KEY (paper_id, author_id)
);
ALTER TABLE paper_authors ADD COLUMN IF NOT EXISTS author_position INTEGER;
ALTER TABLE paper_authors ADD COLUMN IF NOT EXISTS is_corresponding BOOLEAN DEFAULT FALSE;

CREATE TABLE IF NOT EXISTS paper_chunks (
    id SERIAL PRIMARY KEY,
    paper_id INTEGER REFERENCES papers(id) ON DELETE CASCADE,
    chunk_index INTEGER NOT NULL,
    chunk_text TEXT NOT NULL,
    chunk_tokens INTEGER,
    embedding vector(384),
    section_name VARCHAR(255),
    page_number INTEGER,
    char_start INTEGER,
    char_end INTEGER,
    has_math BOOLEAN DEFAULT FALSE,
    has_code BOOLEAN DEFAULT FALSE,
    has_references BOOLEAN DEFAULT FALSE,
    language VARCHAR(10) DEFAULT 'en',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (paper_id, chunk_index)
);
ALTER TABLE paper_chunks ADD COLUMN IF NOT EXISTS chunk_tokens INTEGER;
ALTER TABLE paper_chunks ADD COLUMN IF NOT EXISTS embedding vector(384);
ALTER TABLE paper_chunks ADD COLUMN IF NOT EXISTS section_name VARCHAR(255);
ALTER TABLE paper_chunks ADD COLUMN IF NOT EXISTS page_number INTEGER;
ALTER TABLE paper_chunks ADD COLUMN IF NOT EXISTS char_start INTEGER;
ALTER TABLE paper_chunks ADD COLUMN IF NOT EXISTS char_end INTEGER;
ALTER TABLE paper_chunks ADD COLUMN IF NOT EXISTS has_math BOOLEAN DEFAULT FALSE;
ALTER TABLE paper_chunks ADD COLUMN IF NOT EXISTS has_code BOOLEAN DEFAULT FALSE;
ALTER TABLE paper_chunks ADD COLUMN IF NOT EXISTS has_references BOOLEAN DEFAULT FALSE;
ALTER TABLE paper_chunks ADD COLUMN IF NOT EXISTS language VARCHAR(10) DEFAULT 'en';
ALTER TABLE paper_chunks ADD COLUMN IF NOT EXISTS created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP;

CREATE TABLE IF NOT EXISTS categories (
    code VARCHAR(20) PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT,
    parent_category VARCHAR(20)
);

CREATE TABLE IF NOT EXISTS search_history (
    id SERIAL PRIMARY KEY,
    query_text TEXT NOT NULL,
    query_embedding vector(384),
    result_count INTEGER,
    execution_time_ms INTEGER,
    filters JSONB,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS processing_queue (
    id SERIAL PRIMARY KEY,
    paper_id INTEGER REFERENCES papers(id) ON DELETE CASCADE,
    operation VARCHAR(50) NOT NULL,
    status VARCHAR(20) DEFAULT 'pending',
    priority INTEGER DEFAULT 0,
    retry_count INTEGER DEFAULT 0,
    error_message TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    started_at TIMESTAMP,
    completed_at TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_papers_published_date
    ON papers (published_date DESC);
CREATE INDEX IF NOT EXISTS idx_papers_categories
    ON papers USING GIN (categories);
CREATE INDEX IF NOT EXISTS idx_papers_authors
    ON papers USING GIN (authors);
CREATE UNIQUE INDEX IF NOT EXISTS papers_arxiv_id_key
    ON papers (arxiv_id);
CREATE UNIQUE INDEX IF NOT EXISTS authors_normalized_name_key
    ON authors (normalized_name);
CREATE INDEX IF NOT EXISTS idx_chunks_embedding
    ON paper_chunks USING HNSW (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
CREATE INDEX IF NOT EXISTS idx_chunks_paper_id
    ON paper_chunks (paper_id);
CREATE INDEX IF NOT EXISTS idx_chunks_text_trgm
    ON paper_chunks USING GIN (chunk_text gin_trgm_ops);
CREATE INDEX IF NOT EXISTS idx_authors_name_trgm
    ON authors USING GIN (name gin_trgm_ops);
CREATE INDEX IF NOT EXISTS idx_paper_authors_author_id
    ON paper_authors (author_id);
CREATE INDEX IF NOT EXISTS idx_paper_authors_paper_id_position
    ON paper_authors (paper_id, author_position);
CREATE INDEX IF NOT EXISTS idx_categories_parent_category
    ON categories (parent_category);
CREATE INDEX IF NOT EXISTS idx_search_history_created_at
    ON search_history (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_search_history_query_embedding
    ON search_history USING HNSW (query_embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
CREATE INDEX IF NOT EXISTS idx_queue_status_priority
    ON processing_queue (status, priority DESC);
CREATE INDEX IF NOT EXISTS idx_queue_paper_id
    ON processing_queue (paper_id);
CREATE INDEX IF NOT EXISTS idx_queue_operation_status
    ON processing_queue (operation, status);
