# Models and inference providers

URSA initializes chat and embedding models through LangChain. Model names
normally use the form `<provider>:<model-name>`. Connection settings belong in
an `inference_providers` entry, and `llm_model` and `emb_model` select that
entry with `inference_provider`.

For the standard OpenAI service, no YAML is required. Set `OPENAI_API_KEY` and
run `ursa`; URSA's built-in `openai` provider supplies the endpoint and
defaults.

## Hosted and local model examples

=== "OpenAI (built in)"

    === "macOS/Linux"

        ```bash
        export OPENAI_API_KEY="..."
        ursa
        ```

    === "Windows PowerShell"

        ```powershell
        $env:OPENAI_API_KEY = "..."
        ursa
        ```

    To change only the model in your user config:

    ```yaml
    llm_model:
      model: openai:gpt-5.4
    ```

=== "OpenAI-compatible"

    ```yaml
    inference_providers:
      research_gateway:
        base_url: https://models.example.edu/v1
        api_key:
          env: RESEARCH_LLM_API_KEY
    llm_model:
      model: openai:my-model-name
      inference_provider: research_gateway
    ```

    Use the provider's actual model name, and put the non-secret URL directly
    in the file.

=== "Anthropic"

    ```yaml
    inference_providers:
      anthropic:
        api_key:
          env: ANTHROPIC_API_KEY
    llm_model:
      model: anthropic:claude-sonnet-4-5
      inference_provider: anthropic
    ```

=== "Google GenAI"

    ```yaml
    inference_providers:
      google:
        api_key:
          env: GOOGLE_API_KEY
    llm_model:
      model: google_genai:gemini-2.5-pro
      inference_provider: google
    ```

=== "Ollama"

    Install [Ollama](https://ollama.com/), run `ollama pull gpt-oss:20b`, and
    use:

    ```yaml
    inference_providers:
      local_ollama:
        base_url: http://localhost:11434
    llm_model:
      model: ollama:gpt-oss:20b
      inference_provider: local_ollama
    emb_model:
      model: ollama:nomic-embed-text:latest
      inference_provider: local_ollama
    ```

=== "Azure OpenAI"

    ```yaml
    inference_providers:
      azure:
        base_url: https://your-resource.openai.azure.com/
        api_key:
          env: AZURE_OPENAI_API_KEY
    llm_model:
      model: azure_openai:deployment-name
      inference_provider: azure
    ```

    Azure deployments can require additional provider-specific model fields.
    URSA passes extra model settings through to the LangChain integration.

## Use one provider for chat and embeddings

Models inherit endpoint and credential values from the selected provider. They
can share one provider while using different model names:

```yaml
inference_providers:
  lab:
    base_url: https://models.example.edu/v1
    api_key:
      env: LAB_LLM_API_KEY
llm_model:
  model: openai:chat-model
  inference_provider: lab
emb_model:
  model: openai:embedding-model
  inference_provider: lab
```

A value set directly on a model overrides the provider value. Set a nullable
model field to `null` to clear an inherited value.

## Use a faster model for the command safety check

Every `run_command` call is checked by a model before it runs, which makes
the check a large share of all model calls in a long session. Define a named
tier and assign the `safety` role to it to run the check on a cheaper, faster
model:

```yaml
llm_model:
  model: openai:my-main-model
  inference_provider: company
  reasoning_effort: high
models:
  fast:
    # Leaving out reasoning_effort usually makes a small model answer the
    # safety check faster. Measure it on your own endpoint.
    model: openai:my-small-model
roles:
  safety: fast
```

- A tier takes only the endpoint and credentials (`inference_provider`,
  `base_url`, `api_key`, `ssl_verify`, `model_provider`) from `llm_model`.
  Anything else, such as `reasoning_effort`, `profile` or `extra_body`, must
  be set on the tier. Set a field to `null` on the tier to stop inheriting it.
- `standard` is reserved for `llm_model`. `roles: {safety: standard}` is
  allowed and means the main model.
- A role that names an unknown tier is an error. A role name that is neither
  `safety` nor a known [delegation role](../agents/delegation.md) logs a
  warning when the configuration is loaded and has no effect.
- Tiers are built at startup, so a missing key or unreachable model fails
  immediately. When you switch models with `/model`, tiers follow the new
  endpoint. If a tier cannot be rebuilt, the switch still succeeds and the
  role falls back to the main model.
- If the tier's model errors on a check, URSA retries once on the main model
  before blocking the command. With the sandbox disabled (`URSA_SBX=0`), the
  check always uses the main model.
- `ursa self doctor` probes each tier a role uses.
- Roles other than `safety` choose the model of a
  [delegated role](../agents/delegation.md).

### A tier on a different endpoint or key

A tier can use another inference provider, so a cheap base model and an
expensive checker can sit on different accounts or hosts:

```yaml
inference_providers:
  base_host:
    base_url: https://gateway.example/v1
    api_key: {keyring: true}
  checker_host:
    base_url: https://other-gateway.example/v1
    api_key: {keyring: true}
llm_model:
  model: openai:cheap-large-model
  inference_provider: base_host
models:
  deep:
    model: openai:my-strongest-model
    inference_provider: checker_host
    reasoning_effort: high
roles:
  derivation: deep
  technical-reviewer: deep
```

- A tier that sets its own `inference_provider` or `base_url` and no `api_key`
  does not inherit the main model's key. It uses its provider's key, or no key
  for a bare `base_url`. URSA never sends the main model's key to another
  endpoint on its own.
- A tier that sets neither follows the main model's endpoint and key.
- `ursa self doctor` probes each tier with its own key.

### Tiers in environments

Members of an [agent team](../environments/agent-teams.md),
[symposium](../environments/agent-symposia.md) or Elo environment can name a
tier as their `model`, and every agent in the environment gets the `roles`
models, for example the `safety` check. See
[Model tiers in environments](../environments/index.md#model-tiers).

### Tiers in the dashboard

**Settings → Default config → Model tiers and roles** edits the `models`,
`roles` and `delegates` keys of your user config file, the same file as the
default models above. Each tier has a name, a model, a reasoning effort and an
endpoint: the main model's endpoint and key (the default), one of your
inference providers, a base URL, or none of these. Roles pick a tier, and the
delegates list picks the roles the chat agent may hand jobs to. Keys the file
already holds for a tier are kept while its endpoint stays the same, and the
dashboard never writes a raw API key. Saving works like the rest of that pane:
unrelated settings are kept, a backup is written, and a config that changed on
disk since you opened the pane is refused.

**Settings → LLM** shows the effective tiers, which also include values from
other config layers and from [role files](../agents/delegation.md#role-files).

Sessions use them. Each run records the tiers, roles and delegates it started
with, so editing them affects new runs only:

- The `safety` role (and any other role model) applies to the chat, execute and
  plan-and-execute agents. The other dashboard workflows use the main model.
- The chat agent gets the `delegate` tool when `delegates` is not empty.
- Environment members may name a tier as their `model`, and the `roles` apply
  to each member agent.

A tier follows the main model's endpoint. A session that overrides the main
model's endpoint in its own settings does not move the tiers with it.

A run resolves the credentials of only the tiers it uses, with the same
sources as the main model (`environment`, `keyring`, `stored`). A missing key
rejects the message or launch with a text naming the tier. Keys reach the
run's worker process over stdin, never through its files or command line.

## Temporary CLI overrides

Configuration files are preferable for reusable endpoint settings, but you can
also override any model field for a single run. For example:

=== "macOS/Linux"

    ```bash
    ursa \
      --llm_model.model openai:my-model-name \
      --llm_model.inference_provider research_gateway
    ```

=== "Windows PowerShell"

    ```powershell
    ursa `
      --llm_model.model openai:my-model-name `
      --llm_model.inference_provider research_gateway
    ```

The referenced `research_gateway` still comes from a loaded system, user, or
explicit config file. See [Files, CLI flags, and environment
variables][configuration-files-cli-flags-and-environment-variables] for the
complete precedence order.

## TLS verification

URSA verifies TLS certificates by default and loads the operating system trust
store. For a temporary test endpoint only, you can disable verification on the
provider:

```yaml
inference_providers:
  test_endpoint:
    base_url: https://test-model.example/v1
    ssl_verify: false
```

Disabling verification exposes credentials and traffic to interception. Install
the correct certificate authority instead whenever possible.

## Install additional integrations

URSA includes `langchain-openai`, `langchain-anthropic`,
`langchain-google-genai`, and `langchain-ollama`. Other model integrations use
the corresponding `langchain-*` package. LangGraph extensions, such as durable
checkpoint backends, use `langgraph-*` packages.

=== "ursa self"

    When URSA is installed with `uv tool install ursa-ai`, you can use
    `ursa self modify` to add or remove additional packages from your URSA
    installation:

    ```bash
    ursa self modify --with langgraph-checkpoint-postgres
    ```

    For an additional model provider, replace the `langgraph-*` package with
    its integration package, for example `--with langchain-groq`.

    You can also enable URSA extras with the `--extra` flag. For example, to
    enable the LAMMPS agent:

    ```bash
    ursa self modify --extra lammps
    ```

=== "uv tool installation"

    Recreate URSA's isolated tool environment and add the required package with
    `--with`. This example adds PostgreSQL checkpoint support:

    === "macOS/Linux"

        ```bash
        uv tool install --force \
          --python 3.13 \
          --with langgraph-checkpoint-postgres \
          'ursa-ai[dashboard]'
        ```

    === "Windows PowerShell"

        ```powershell
        uv tool install --force `
          --python 3.13 `
          --with langgraph-checkpoint-postgres `
          'ursa-ai[dashboard]'
        ```

    For an additional model provider, replace the `langgraph-*` package with
    its integration package, for example `--with langchain-groq`.

=== "uv virtual environment — macOS/Linux"

    ```bash
    uv venv
    source .venv/bin/activate
    uv pip install 'ursa-ai[dashboard]' langgraph-checkpoint-postgres
    ```

=== "uv virtual environment — Windows PowerShell"

    ```powershell
    uv venv
    .\.venv\Scripts\Activate.ps1
    uv pip install 'ursa-ai[dashboard]' langgraph-checkpoint-postgres
    ```

Packages must be installed in the same environment as URSA. Installing them in
an unrelated project environment will not make them available to a `uv tool`
installation.

## Local-model caveats

Local models vary in tool-calling support, context length, instruction
following, and their ability to recover from execution errors. For
execution-heavy workflows, choose a model with reliable tool calling and test
it first in a disposable workspace.

## Endpoint controls

For controlled environments, combine custom endpoints with URSA groups and
allowed base URLs. See
[Groups and endpoint security](../persistence/groups-and-security.md).
