.PHONY: up down logs status clean setup-db help

COMPOSE := docker compose -f docker-compose.kag.yml
PG_USER ?= postgres
PG_DATABASE ?= kag2
NEO4J_USERNAME ?= neo4j
NEO4J_PASSWORD ?= neo4j_password

help:
	@echo "Data services:  up  setup-db  status  logs  down  clean"
	@echo ""
	@echo "The FastAPI app runs in-process on the host (python app.py);"
	@echo "ingestion is in-process — there are no separate worker containers."

# ═══════════════════════════════════════════════════════════════════════════
#  Data services (Redis, Neo4j, PostgreSQL)
# ═══════════════════════════════════════════════════════════════════════════
# Start databases only (Redis, Neo4j, PostgreSQL)
up:
	$(COMPOSE) up -d kag-redis kag-neo4j kag-postgres
	@echo "Waiting for databases to be healthy..."
	$(COMPOSE) exec kag-redis redis-cli ping
	@echo "Databases are up."

# Setup database tables and extensions (run after 'make up')
setup-db: up
	@echo "Setting up pgvector extension and tables..."
	$(COMPOSE) exec kag-postgres sh -lc "psql -U $(PG_USER) -d postgres -tAc \"SELECT 1 FROM pg_database WHERE datname='$(PG_DATABASE)'\" | grep -q 1 || psql -U $(PG_USER) -d postgres -c \"CREATE DATABASE $(PG_DATABASE);\""
	$(COMPOSE) exec kag-postgres psql -U $(PG_USER) -d $(PG_DATABASE) -c "CREATE EXTENSION IF NOT EXISTS vector;"
	$(COMPOSE) exec kag-postgres psql -U $(PG_USER) -d $(PG_DATABASE) -c "CREATE TABLE IF NOT EXISTS embeddings (id TEXT PRIMARY KEY, namespace TEXT NOT NULL DEFAULT 'default', embedding vector(768), metadata JSONB DEFAULT '{}', created_at TIMESTAMP DEFAULT NOW());"
	$(COMPOSE) exec kag-postgres psql -U $(PG_USER) -d $(PG_DATABASE) -c "CREATE INDEX IF NOT EXISTS idx_embeddings_namespace ON embeddings(namespace);"
	$(COMPOSE) exec kag-postgres psql -U $(PG_USER) -d $(PG_DATABASE) -c "CREATE INDEX IF NOT EXISTS idx_embeddings_vec ON embeddings USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100);"
	@echo "Creating Neo4j constraints..."
	$(COMPOSE) exec kag-neo4j cypher-shell -u $(NEO4J_USERNAME) -p $(NEO4J_PASSWORD) "CREATE CONSTRAINT IF NOT EXISTS FOR (e:Entity) REQUIRE e.id IS UNIQUE;"
	@echo "Database setup complete."

# ═══════════════════════════════════════════════════════════════════════════
#  Status / teardown
# ═══════════════════════════════════════════════════════════════════════════
# Follow data-service logs.
logs:
	$(COMPOSE) logs -f kag-redis kag-neo4j kag-postgres

# Show status of all containers.
status:
	$(COMPOSE) ps

# Stop everything.
down:
	$(COMPOSE) down

# Remove volumes and all data.
clean:
	$(COMPOSE) down -v
	@echo "All data volumes removed."
