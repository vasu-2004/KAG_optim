# secrets/

## Vertex AI — reuse your existing gcloud login (no new credentials)

The app authenticates to Vertex with the **Application Default Credentials**
you already created on the host via:

```bash
gcloud auth application-default login
```

You only set `MODEL_PROJECT_ID` + `MODEL_LOCATION` (and `MODEL_PROVIDER`,
`GOOGLE_GENAI_USE_VERTEXAI=true`) — no JSON key files to manage.

`secrets/gcloud/` and `GCLOUD_CONFIG_DIR` remain available if you prefer to point
the SDK at an explicit gcloud config dir; its contents are gitignored.
