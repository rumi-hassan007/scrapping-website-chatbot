
CREATE TABLE IF NOT EXISTS message(
                  id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                  session_id INTEGER,
                  role TEXT CHECK (role IN ('system','user','assistant')),
                  content TEXT NOT NULL,

                  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),

                  metadata JSONB,

                  FOREIGN KEY(session_id) REFERENCES session(id) ON DELETE CASCADE
);

CREATE INDEX idx_message_session_id ON message(session_id);
CREATE INDEX idx_message_created_at ON message(created_at);