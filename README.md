# FastAPI Migration Automation

Local-first backend for migration automation workflows built with:

- `FastAPI` for HTTP APIs
- `boto3` for AWS access
- `LangChain` for model/tool integration
- `LangGraph` for approval-gated agent orchestration
- `Ollama` as the default local model provider
- `OpenAI` as an optional hosted model provider

## Features

- Direct S3 APIs for listing buckets, listing objects, reading objects, and writing text or JSON objects
- Agent endpoint that can interpret natural language requests and execute safe S3 actions
- Unified LLM endpoint that routes to AWS, Azure Blob, or SAP tool calls from one API path
- Human approval gate for write operations using LangGraph interrupts
- SQLite-backed approval metadata and optional LangGraph checkpoint persistence

## Quick Start

1. Create a virtual environment and install dependencies.
2. Create a local `.env` from `.env.example`.
3. Add your AWS credentials and S3 settings to `.env`.
4. Run the API:

```bash
uvicorn app.main:app --reload
```

## Local AWS Setup

For local development, the app can authenticate directly from `.env`. It will try AWS credentials in this order:

1. `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`
2. `AWS_PROFILE`
3. Standard boto3 default credential chain

Initial S3 defaults for this project:

```env
AWS_REGION=ap-south-1
ALLOWED_BUCKETS=agentic-ai-migration-bkt
ALLOWED_PREFIXES_JSON={"agentic-ai-migration-bkt":["landing/"]}
```

Example local `.env`:

```env
AWS_REGION=ap-south-1
AWS_ACCESS_KEY_ID=your-access-key-id
AWS_SECRET_ACCESS_KEY=your-secret-access-key
AWS_SESSION_TOKEN=
AWS_PROFILE=
ALLOWED_BUCKETS=agentic-ai-migration-bkt
ALLOWED_PREFIXES_JSON={"agentic-ai-migration-bkt":["landing/"]}
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=gpt-oss:20b
OPENAI_API_KEY=
OPENAI_MODEL=gpt-4.1-mini
AZURE_OPENAI_ENDPOINT=https://<your-resource>.cognitiveservices.azure.com/
AZURE_OPENAI_API_KEY=
AZURE_OPENAI_DEPLOYMENT=gpt-4o
AZURE_OPENAI_API_VERSION=2024-02-15-preview
SQLITE_PATH=./var/app.db
```
Set `LLM_PROVIDER=openai` to use OpenAI API keys (`sk-...`).
Set `LLM_PROVIDER=azure_openai` to use Azure OpenAI credentials.

TLS settings for corporate/proxy environments:

```env
SSL_VERIFY=true
SSL_CA_BUNDLE=
```

If your network uses TLS inspection, set `SSL_CA_BUNDLE` to your corporate CA bundle path.
Use `SSL_VERIFY=false` only as a temporary fallback.

Keep `.env` local only. Do not commit AWS credentials to source control.

## SAP OData metadata CSV

After selecting a Key Vault and storage account in a SAP S/4HANA chat, choose **Generate SAP metadata CSV**. Enter the Gateway HTTPS address, OData V2 service name (such as `API_SALES_ORDER_SRV`), SAP client ID, and SAP username and password. The app builds the `$metadata` URL and verifies the connection before asking for an entity such as `A_SalesOrder`.

For another entity in the same service, enter its name or ask for its metadata in the same chat. The CSV retains the fields for previously exported entities. To connect to another service, choose **Change SAP service** or enter the new service in the form shown when the requested table cannot be found.

Set `SAP_ODATA_ALLOWED_ORIGINS` to the approved HTTPS Gateway origins, separated by commas. When one origin is configured, the form fills it in. Use `SSL_CA_BUNDLE` when the Gateway certificate uses a private CA. The chat stores the connection in its selected Key Vault and writes the CSV to `landing/config/sap_metadata_config/sap_metadata_config.csv` in its selected storage account. The session's Azure identity needs secret read/write access to the vault and read/write access to blobs in `landing`.

Run the backend on a machine with a route to the SAP Gateway. For a private Gateway, verify that the backend host can reach its HTTPS port over the relevant VPN or private network.

Azure chat connections use an encrypted copy of the client secret to sign in after a backend restart. For local development, keep the generated `.azure-key` sidecar with the SQLite database and restrict access to both files. For deployed environments, set `AZURE_TARGET_CREDENTIAL_KEY` to a stable Fernet key from the environment's secret store. Older chats that lost their client secret can recover through the **Reconnect Azure** form.

## Key Endpoints

- `GET /health`
- `GET /v1/s3/buckets`
- `GET /v1/s3/objects?bucket=...&prefix=...`
- `GET /v1/s3/object?bucket=...&key=...`
- `PUT /v1/s3/object`
- `POST /v1/llm/run`

Unified endpoint payload:

```json
{
  "domain": "auto",
  "message": "Fetch KNA1 data and write parquet to azure blob path sap/KNA1.parquet",
  "approval_id": null,
  "approve": null
}
```

`domain` values:
- `auto` (default): infer `aws`, `azure`, or `sap` from request
- `aws`: force S3 agent flow
- `azure`: force Azure Blob write flow
- `sap`: force SAP agent flow
