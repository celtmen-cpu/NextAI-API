# NextAI-API

API d'intelligence artificielle légère, auto-hébergée, avec une route de chat compatible avec le format OpenAI.

Le serveur charge **HuggingFaceTB/SmolLM2-135M-Instruct** au démarrage, télécharge les poids depuis Hugging Face au premier lancement, puis exécute l'inférence en CPU avec PyTorch et FastAPI.

Le dépôt ne contient aucun poids de modèle et aucune clé secrète.

## Fonctionnalités

- Modèle SmolLM2-135M-Instruct téléchargé automatiquement depuis Hugging Face.
- Inférence PyTorch en CPU, sans GPU obligatoire.
- Chargement du modèle une seule fois, au démarrage du serveur.
- Route `/v1/chat/completions` au format OpenAI.
- Longueur d'entrée et de sortie limitée.
- File d'attente et nombre de générations simultanées limité.
- Gestion des erreurs et réponses d'erreur au format OpenAI.
- Image Docker et unité systemd fournies.

## Modèle

| Paramètre | Valeur |
|---|---|
| Identifiant | `HuggingFaceTB/SmolLM2-135M-Instruct` |
| Paramètres | 135 millions |
| Contexte maximal | 8192 tokens |
| Poids téléchargés | environ 270 Mo |
| Précision par défaut | `float16` si le CPU le supporte, sinon `float32` |
| Licence du modèle | Apache-2.0 (voir la carte du modèle sur Hugging Face) |

SmolLM2-135M est un petit modèle. Il répond correctement à des questions simples et à des tâches courtes. Il ne remplace pas un grand modèle pour les raisonnements complexes.

## Structure

```text
NextAI-API/
├── app/
│   ├── __init__.py
│   ├── main.py          # application FastAPI et routes
│   ├── inference.py     # chargement du modèle, file d'attente, génération
│   ├── config.py        # configuration depuis les variables d'environnement
│   └── schemas.py       # modèles Pydantic des requêtes et réponses
├── requirements.txt
├── Dockerfile
├── README.md
├── .gitignore
└── .env.example
```

## Prérequis

- Linux x86_64 (Ubuntu 22.04 ou plus récent recommandé).
- Python 3.11 ou 3.12.
- 1 Go de RAM minimum. 1 Go de swap est conseillé.
- 1,5 Go d'espace disque libre.
- Accès réseau à `huggingface.co` au premier lancement.

## Installation locale

```bash
git clone https://github.com/celtmen-cpu/NextAI-API.git
cd NextAI-API

python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

cp .env.example .env
```

`requirements.txt` installe PyTorch CPU (`torch==2.6.0+cpu`) pour Linux. Sous macOS, installez la version locale de PyTorch, puis les autres paquets :

```bash
pip install torch==2.6.0
pip install fastapi==0.115.11 "uvicorn[standard]==0.34.0" transformers==4.49.0 python-dotenv==1.0.1
```

## Configuration

Toutes les valeurs ont un défaut. Copiez `.env.example` vers `.env` et modifiez-le si besoin.

| Variable | Défaut | Description |
|---|---|---|
| `MODEL_ID` | `HuggingFaceTB/SmolLM2-135M-Instruct` | Modèle Hugging Face à charger. |
| `MODEL_REVISION` | vide | Révision ou branche du modèle. Vide = révision par défaut. |
| `DEVICE` | `cpu` | `cpu`, `cuda`, `cuda:0` ou `mps`. Le GPU est optionnel. |
| `DTYPE` | `auto` | `auto`, `float16`, `float32` ou `bfloat16`. |
| `HF_HOME` | `.hf-cache` | Dossier de téléchargement du modèle. Ne pas versionner. |
| `MAX_INPUT_TOKENS` | `1024` | Nombre maximal de tokens d'entrée. |
| `MAX_NEW_TOKENS` | `256` | Longueur de sortie par défaut. |
| `MAX_NEW_TOKENS_LIMIT` | `512` | Plafond absolu pour toute requête. |
| `MAX_CONCURRENT_GENERATIONS` | `1` | Générations simultanées. Garder 1 sur 1 Go de RAM. |
| `QUEUE_TIMEOUT_SECONDS` | `120` | Attente maximale dans la file. |
| `TORCH_NUM_THREADS` | `2` | Threads CPU utilisés par PyTorch. |
| `DEFAULT_TEMPERATURE` | `0.7` | Température par défaut. `0` = décodage glouton. |
| `DEFAULT_TOP_P` | `0.95` | top-p par défaut. |
| `DEFAULT_TOP_K` | `50` | top-k par défaut. |
| `DEFAULT_REPETITION_PENALTY` | `1.1` | Pénalité de répétition par défaut. |
| `LOG_LEVEL` | `INFO` | Niveau de log du serveur. |
| `CORS_ORIGINS` | `*` | Origines navigateur autorisées, séparées par des virgules. |

`MAX_INPUT_TOKENS + MAX_NEW_TOKENS_LIMIT` ne doit pas dépasser 8192, la taille de contexte du modèle. Le serveur refuse de démarrer avec une configuration invalide.

Aucune clé API n'est requise. Pour un accès public, placez le serveur derrière un reverse proxy avec HTTPS et authentification.

Par défaut, `CORS_ORIGINS=*` autorise une interface web servie depuis une autre adresse à appeler l'API. Pour restreindre l'accès, utilisez par exemple `CORS_ORIGINS=https://chat.example.com`.

## Démarrage

```bash
source .venv/bin/activate
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

Utilisez toujours `--workers 1`. Chaque worker charge une copie complète du modèle en mémoire.

Au premier lancement, le modèle est téléchargé dans `HF_HOME` puis chargé. Les démarrages suivants utilisent le cache local. Le serveur n'accepte les requêtes qu'une fois le modèle chargé.

- Documentation interactive : `http://localhost:8000/docs`
- Documentation OpenAPI : `http://localhost:8000/openapi.json`

## Endpoints

| Méthode | Route | Description |
|---|---|---|
| `GET` | `/` | Informations générales sur l'API. |
| `GET` | `/health` | État du serveur, du modèle et de la file d'attente. |
| `GET` | `/models` | Liste des modèles disponibles. |
| `POST` | `/v1/chat/completions` | Conversation au format OpenAI. |
| `POST` | `/v1/generate` | Génération de texte simple à partir d'une instruction. |

### GET /

```bash
curl -s http://localhost:8000/
```

```json
{
  "name": "NextAI-API",
  "version": "1.0.0",
  "description": "Self-hosted AI API for HuggingFaceTB/SmolLM2-135M-Instruct. Chat responses follow the OpenAI chat.completion format.",
  "model": "HuggingFaceTB/SmolLM2-135M-Instruct",
  "device": "cpu",
  "dtype": "float16",
  "docs": "/docs",
  "endpoints": [
    "GET /",
    "GET /health",
    "GET /models",
    "POST /v1/chat/completions",
    "POST /v1/generate"
  ]
}
```

### GET /health

```bash
curl -s http://localhost:8000/health
```

```json
{
  "status": "ok",
  "uptime_seconds": 42.51,
  "model": "HuggingFaceTB/SmolLM2-135M-Instruct",
  "model_loaded": true,
  "device": "cpu",
  "dtype": "float16",
  "queue": {
    "active": 0,
    "waiting": 0,
    "max_concurrent": 1
  }
}
```

### GET /models

```bash
curl -s http://localhost:8000/models
```

```json
{
  "object": "list",
  "data": [
    {
      "id": "HuggingFaceTB/SmolLM2-135M-Instruct",
      "object": "model",
      "created": 1765000000,
      "owned_by": "nextai",
      "context_length": 8192,
      "max_input_tokens": 1024,
      "max_output_tokens": 512,
      "dtype": "float16"
    }
  ]
}
```

### POST /v1/chat/completions

Requête au format OpenAI. Le champ `model` est facultatif. Les champs OpenAI non utilisés sont ignorés. Le streaming n'est pas pris en charge : `stream` doit rester `false`.

```bash
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "HuggingFaceTB/SmolLM2-135M-Instruct",
    "messages": [
      {"role": "system", "content": "Tu es un assistant concis."},
      {"role": "user", "content": "Quelle est la capitale de la France ?"}
    ],
    "max_tokens": 64,
    "temperature": 0.2
  }'
```

```json
{
  "id": "chatcmpl-3f6c2b1a9d7e4c58a1b2c3d4e5f60718",
  "object": "chat.completion",
  "created": 1765000000,
  "model": "HuggingFaceTB/SmolLM2-135M-Instruct",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "La capitale de la France est Paris."
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 39,
    "completion_tokens": 9,
    "total_tokens": 48
  }
}
```

Champs acceptés :

| Champ | Type | Description |
|---|---|---|
| `messages` | tableau, obligatoire | Messages `system`, `user` ou `assistant`, avec `content` texte. |
| `model` | chaîne | Identifiant du modèle ou `default`. |
| `temperature` | nombre | Entre 0 et 2. `0` = glouton. |
| `top_p` | nombre | Entre 0 et 1. |
| `top_k` | entier | Entre 0 et 100. `0` désactive le filtre. |
| `max_tokens` | entier | Nouveaux tokens. Plafonné par `MAX_NEW_TOKENS_LIMIT`. |
| `repetition_penalty` | nombre | Entre 0 et 3. |
| `stream` | booléen | Doit être `false`. |

### POST /v1/generate

Le prompt est envoyé au modèle comme un message `user`, car SmolLM2 est un modèle instruct. Le serveur renvoie le texte généré, sans structure de conversation.

```bash
curl -s http://localhost:8000/v1/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Explique la photosynthèse en une phrase.",
    "max_new_tokens": 48,
    "temperature": 0.7
  }'
```

```json
{
  "model": "HuggingFaceTB/SmolLM2-135M-Instruct",
  "created": 1765000000,
  "text": "La photosynthèse permet aux plantes de convertir la lumière du soleil en énergie chimique.",
  "finish_reason": "stop",
  "usage": {
    "prompt_tokens": 12,
    "completion_tokens": 14,
    "total_tokens": 26
  }
}
```

## Erreurs

Les erreurs utilisent le format OpenAI :

```json
{
  "error": {
    "message": "Model 'unknown' is not available. Call GET /models to list models.",
    "type": "invalid_request_error",
    "param": null,
    "code": null
  }
}
```

| Code HTTP | Cas |
|---|---|
| `400` | Prompt ou messages vides, ou conversation impossible à formater. |
| `404` | Modèle demandé inconnu. |
| `422` | Corps de requête invalide, ou `stream=true`. |
| `503` | Modèle en chargement, ou attente dans la file trop longue. |
| `500` | Erreur interne. Les détails sont écrits dans les logs du serveur. |

En cas de `503` lié à la file d'attente, l'en-tête `Retry-After` indique le délai conseillé.

## Docker

Construire l'image :

```bash
docker build -t nextai-api .
```

Démarrer le conteneur avec un volume pour garder le modèle téléchargé :

```bash
docker run -d \
  --name nextai-api \
  --restart unless-stopped \
  -p 8000:8000 \
  -v nextai-models:/models/huggingface \
  nextai-api
```

Suivre le premier démarrage (téléchargement du modèle compris) :

```bash
docker logs -f nextai-api
```

L'image expose `GET /health` comme healthcheck. Le `start-period` est de 10 minutes pour laisser le temps au premier téléchargement.

Sans le volume `nextai-models`, le modèle est téléchargé à nouveau à chaque nouveau conteneur.

## Déploiement Linux avec 1 Go de RAM

### 1. Ajouter du swap

Le swap évite un arrêt brutal pendant le chargement du modèle.

```bash
sudo fallocate -l 1G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

### 2. Installer l'application

```bash
sudo apt update
sudo apt install -y python3.11 python3.11-venv

sudo useradd --system --create-home --home-dir /opt/nextai nextai
sudo mkdir -p /opt/NextAI-API
sudo cp -r . /opt/NextAI-API
sudo chown -R nextai:nextai /opt/NextAI-API

sudo -u nextai python3.11 -m venv /opt/NextAI-API/.venv
sudo -u nextai /opt/NextAI-API/.venv/bin/pip install --upgrade pip
sudo -u nextai /opt/NextAI-API/.venv/bin/pip install -r /opt/NextAI-API/requirements.txt

sudo -u nextai cp /opt/NextAI-API/.env.example /opt/NextAI-API/.env
sudo -u nextai sed -i 's|^HF_HOME=.*|HF_HOME=/opt/NextAI-API/.hf-cache|' /opt/NextAI-API/.env
```

### 3. Créer le service systemd

Fichier `/etc/systemd/system/nextai-api.service` :

```ini
[Unit]
Description=NextAI-API (SmolLM2-135M-Instruct)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=nextai
Group=nextai
WorkingDirectory=/opt/NextAI-API
EnvironmentFile=/opt/NextAI-API/.env
ExecStart=/opt/NextAI-API/.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
Restart=on-failure
RestartSec=5
NoNewPrivileges=true
PrivateTmp=true

[Install]
WantedBy=multi-user.target
```

Activer et démarrer :

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now nextai-api
sudo journalctl -u nextai-api -f
```

Attendre que `/health` réponde avec `"model_loaded": true` :

```bash
until curl -fsS http://127.0.0.1:8000/health; do sleep 5; done
```

### 4. Réglages recommandés pour 1 Go

Dans `/opt/NextAI-API/.env` :

```dotenv
DTYPE=float16
MAX_INPUT_TOKENS=512
MAX_NEW_TOKENS=128
MAX_NEW_TOKENS_LIMIT=256
MAX_CONCURRENT_GENERATIONS=1
TORCH_NUM_THREADS=1
```

Puis `sudo systemctl restart nextai-api`.

Si le service est tué avec `Killed` dans les logs, la mémoire est insuffisante : gardez `DTYPE=float16`, baissez encore les limites, vérifiez que le swap est actif avec `free -h` et surveillez la consommation avec `systemctl status nextai-api`.

### 5. Accès public

NextAI-API ne fournit pas d'authentification. Pour une exposition sur Internet, utilisez un reverse proxy (Caddy ou Nginx) avec HTTPS et une authentification, ou gardez le serveur sur un réseau privé.

## Limites et mémoire

- Une seule génération tourne par défaut. Les autres requêtes attendent dans la file. C'est le comportement attendu sur un petit serveur.
- L'entrée est tronquée à `MAX_INPUT_TOKENS`. La fin de la conversation est conservée.
- La sortie est limitée par `MAX_NEW_TOKENS` et jamais au-delà de `MAX_NEW_TOKENS_LIMIT`.
- La génération en CPU est lente par rapport à un GPU. La latence augmente avec le nombre de tokens produits.
- `float16` réduit la mémoire utilisée. Sur certains CPU, `float32` peut être plus rapide : testez `DTYPE=float32` si la RAM le permet.
- Ne lancez pas plusieurs workers Uvicorn : chacun chargerait le modèle.

## Dépannage

| Problème | Solution |
|---|---|
| Le téléchargement échoue | Vérifiez l'accès à `huggingface.co` et les droits d'écriture sur `HF_HOME`. |
| `Killed` pendant le chargement | Ajoutez du swap, utilisez `DTYPE=float16` et baissez les limites. |
| Connexion refusée | Vérifiez l'adresse d'écoute `0.0.0.0`, le port 8000 et le pare-feu. |
| Génération très lente | Baissez `MAX_NEW_TOKENS`, `MAX_INPUT_TOKENS` et `TORCH_NUM_THREADS`. |
| Réponses vides | Le petit modèle a produit un token de fin immédiatement. Reformulez le prompt. |
| `stream=true` refusé | Le streaming n'est pas implémenté. Utilisez `stream=false`. |

Pour un accès Hugging Face soumis à des limites, définissez `HF_TOKEN` dans l'environnement du service. Ne mettez jamais ce token dans le dépôt ni dans `.env.example`.
