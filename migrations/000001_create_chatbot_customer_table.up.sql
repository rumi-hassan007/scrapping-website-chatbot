CREATE TABLE IF NOT EXISTS customer(

                  id INTEGER GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                  token TEXT UNIQUE,
                  name VARCHAR(100),
                  email VARCHAR(100) UNIQUE, 
                  phone VARCHAR(20),
                  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
                  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()


)

