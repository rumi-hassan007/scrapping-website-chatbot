CREATE TABLE IF NOT EXISTS session(
                  id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                  customer_id INTEGER,
                  token TEXT UNIQUE,
                  created_at TIMESTAMPTZ NOT NULL default now(),
                  last_active TIMESTAMPTZ NOT NULL default now(),
                  metadata    JSONB,
                  FOREIGN KEY(customer_id) REFERENCES customer(id) ON DELETE CASCADE
                  );

CREATE INDEX idx_session_customer_id ON session(customer_id);
