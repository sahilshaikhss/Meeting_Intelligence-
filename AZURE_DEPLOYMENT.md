# Azure App Service deployment

This project deploys the chat interface to a Linux Python 3.11 App Service. Host recording stays on the local installation. The app uses Azure OpenAI for answers and Azure Speech for chat voice input. The existing local embedding and reranking models run on the App Service instance.

## App Service settings

In the Web App, open **Settings > Environment variables > App settings**. Set:

* `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_DEPLOYMENT`, `AZURE_OPENAI_API_VERSION` from your Azure OpenAI resource.
* `AZURE_SPEECH_KEY` and `AZURE_SPEECH_REGION` from your Azure Speech resource; use the Speech resource's actual region, such as `koreacentral`.
* `GENAI_EMP_CODE`, `MLOPS_EMP_CODE`, `SOLUTIONS_EMP_CODE`, `PRODUCT_EMP_CODE`: the existing department access codes.
* `SESSION_SECRET`: a long random secret.
* `SCM_DO_BUILD_DURING_DEPLOYMENT`: `true`.

Save and apply the settings. Under **Configuration > Stack settings**, choose Python 3.11 and set the startup command to:

```
bash backend/scripts/azure-appservice-start.sh
```

Do not put credentials in the repository or share them in chat. App Service, Azure OpenAI, and Speech can each incur charges. The B1 plan may not have enough memory for both local search models; check App Service logs and memory usage if it fails.

## GitHub authentication

The workflow `.github/workflows/azure-deployment.yml` uses Azure OpenID Connect. In Microsoft Entra ID, create or use an app registration and add a federated credential for GitHub Actions with organization `sahilshaikhss`, repository `Meeting_Intelligence-`, entity type branch, and branch `main`. Grant its service principal **Website Contributor** on the new Web App (or an appropriately scoped role that permits deployment). Set these GitHub repository Actions secrets in **Settings > Secrets and variables > Actions**:

* `AZURE_CLIENT_ID`: app registration application/client ID.
* `AZURE_TENANT_ID`: directory/tenant ID.
* `AZURE_SUBSCRIPTION_ID`: Azure subscription ID.

Under the **Variables** tab add `AZURE_WEBAPP_NAME` with the exact App Service name `meetingintelligence212`. On GitHub open **Actions > Deploy Azure chatbot > Run workflow**, choose `main`, and run it. The build may take time while Azure installs Python dependencies. Check the workflow and App Service log stream if startup fails.

## Knowledge data

The first startup seeds `/home/meeting-intelligence/data` from the data tracked in the deployed repository. Local files that are ignored by Git are not included. Later local meeting and document updates are not automatically synchronized to Azure. The persistent cloud data is retained across redeployments, so GitHub changes do not automatically replace it. Set up an explicit private data transfer and indexing process before relying on newly created local content.

The deployment package contains tracked data. Keep the repository private and review tracked files before deploying. App Service storage is persistent under `/home`, but it is not a backup.
