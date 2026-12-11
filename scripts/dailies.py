"""Crea y cierra los dailies del Project de GitHub según la hora de Madrid.

- De 9:00 a 19:59 (Madrid) crea el item de borrador "Daily DD/MM/YYYY" en la columna In progress,
  si no existe todavía. Es idempotente: las ejecuciones repetidas no duplican el daily.
- De 20:00 a 23:59 (Madrid) mueve el daily del día a la columna Done (historial).
  Es idempotente y no hace nada si el daily no existe.
- De 0:00 a 8:59 (Madrid) cierra el daily del día anterior, por si quedó en In progress
  porque GitHub omitió las ejecuciones de la noche. Es idempotente.

Se ejecuta cada hora desde GitHub Actions. Usar una ventana en vez de una hora exacta evita
perder la acción si GitHub retrasa o salta una ejecución programada.

Requiere la variable de entorno GH_TOKEN con permisos de Projects. El valor se sanea
(sin espacios ni saltos de línea) antes de usarlo; si no es válido, el script falla con un
mensaje claro en lugar de un error HTTP críptico.
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

ORG = "IA-P1-BCN"
PROJECT_NUMBER = 82
PROJECT_ID = "PVT_kwDOE6KzAs4BvNLg"
STATUS_FIELD_ID = "PVTSSF_lADOE6KzAs4BvNLgzhtORIE"
STATUS_IN_PROGRESS = "3c832ed1"
STATUS_DONE = "35ca0608"
CREATE_FROM_HOUR = 9  # inclusive
DONE_FROM_HOUR = 20  # inclusive; hasta medianoche
TIMEZONE = "Europe/Madrid"
TOKEN_ENV_VAR = "GH_TOKEN"

TEMPLATE = """Daily {date}

## Pedro
- **Qué hice ayer (o en la última sesión):**
  -
- **Qué voy a hacer hoy:**
  -
- **Bloqueos o dudas:**
  - Ninguno

## Beste
- **Qué hice ayer (o en la última sesión):**
  -
- **Qué voy a hacer hoy:**
  -
- **Bloqueos o dudas:**
  - Ninguno

## Miguel
- **Qué hice ayer (o en la última sesión):**
  -
- **Qué voy a hacer hoy:**
  -
- **Bloqueos o dudas:**
  - Ninguno
"""


def sanear_token(valor):
    """Valida el token de GitHub y devuelve su versión sin espacios en los extremos.

    Un secreto pegado con un salto de línea o un espacio produce un error HTTP poco claro
    ("invalid header field value"), así que se detecta antes de llamar a la API.

    Args:
        valor: Valor crudo de la variable de entorno GH_TOKEN (puede ser None).

    Returns:
        Token sin espacios en los extremos.

    Raises:
        RuntimeError: Si el token está vacío o contiene espacios o saltos de línea internos.
    """
    token = (valor or "").strip()
    if not token or any(caracter.isspace() for caracter in token):
        raise RuntimeError(
            "GH_TOKEN vacío o con espacios/saltos de línea; revisa el secreto PROJECTS_TOKEN"
        )
    return token


def run_graphql(query, **variables):
    """Ejecuta una consulta o mutación GraphQL con `gh api graphql` y devuelve el JSON de respuesta.

    El token se toma de GH_TOKEN, se sanea con `sanear_token` y se pasa a `gh` en un entorno propio.

    Args:
        query: Texto de la consulta GraphQL.
        **variables: Variables de la consulta, enviadas como cadenas.

    Returns:
        dict con la clave "data". Lanza RuntimeError si el token no es válido, si `gh` falla
        o si la respuesta contiene errores.
    """
    token = sanear_token(os.environ.get(TOKEN_ENV_VAR))
    cmd = ["gh", "api", "graphql", "-f", f"query={query}"]
    for key, value in variables.items():
        cmd += ["-f", f"{key}={value}"]
    entorno = {**os.environ, TOKEN_ENV_VAR: token}
    result = subprocess.run(cmd, capture_output=True, text=True, check=False, env=entorno)
    if result.returncode != 0:
        raise RuntimeError(f"gh api graphql falló: {result.stderr.strip()}")
    payload = json.loads(result.stdout)
    if payload.get("errors"):
        raise RuntimeError(f"GraphQL devolvió errores: {payload['errors']}")
    return payload["data"]


def local_now():
    """Devuelve la fecha y hora actuales en la zona horaria de Madrid.

    Returns:
        datetime con zona horaria Europe/Madrid.
    """
    return datetime.now(ZoneInfo(TIMEZONE))


def find_daily_item(title):
    """Busca el item de borrador del Project con el título indicado.

    Args:
        title: Título exacto del daily, p. ej. "Daily 09/12/2026".

    Returns:
        ID del item de proyecto si existe, o None.
    """
    cursor = None
    while True:
        after = f', after: "{cursor}"' if cursor else ""
        query = (
            "query($id: ID!) { node(id: $id) { ... on ProjectV2 { items(first: 100%s) {"
            " pageInfo { hasNextPage endCursor }"
            " nodes { id content { ... on DraftIssue { title } } } } } } }" % after
        )
        data = run_graphql(query, id=PROJECT_ID)
        items = data["node"]["items"]
        for item in items["nodes"]:
            content = item.get("content") or {}
            if content.get("title") == title:
                return item["id"]
        if not items["pageInfo"]["hasNextPage"]:
            return None
        cursor = items["pageInfo"]["endCursor"]


def create_daily(date_label):
    """Crea el daily del día en la columna In progress si todavía no existe.

    Args:
        date_label: Fecha en formato DD/MM/YYYY.

    Returns:
        ID del item creado o existente.
    """
    title = f"Daily {date_label}"
    existing = find_daily_item(title)
    if existing:
        print(f"Ya existe '{title}'; no se crea de nuevo.")
        return existing

    mutation = (
        "mutation($projectId: ID!, $title: String!, $body: String!) {"
        " addProjectV2DraftIssue(input: {projectId: $projectId, title: $title, body: $body})"
        " { projectItem { id } } }"
    )
    data = run_graphql(mutation, projectId=PROJECT_ID, title=title, body=TEMPLATE.format(date=date_label))
    item_id = data["addProjectV2DraftIssue"]["projectItem"]["id"]
    set_status(item_id, STATUS_IN_PROGRESS)
    print(f"Creado '{title}' en In progress.")
    return item_id


def set_status(item_id, option_id):
    """Asigna una opción del campo Status a un item del Project.

    Args:
        item_id: ID del item de proyecto.
        option_id: ID de la opción de Status (In progress o Done).
    """
    mutation = (
        "mutation($projectId: ID!, $itemId: ID!, $fieldId: ID!, $optionId: String!) {"
        " updateProjectV2ItemFieldValue(input: {projectId: $projectId, itemId: $itemId,"
        " fieldId: $fieldId, value: {singleSelectOptionId: $optionId}})"
        " { projectV2Item { id } } }"
    )
    run_graphql(
        mutation,
        projectId=PROJECT_ID,
        itemId=item_id,
        fieldId=STATUS_FIELD_ID,
        optionId=option_id,
    )


def close_daily(date_label):
    """Mueve el daily del día a la columna Done. No hace nada si el daily no existe.

    Args:
        date_label: Fecha en formato DD/MM/YYYY.
    """
    title = f"Daily {date_label}"
    item_id = find_daily_item(title)
    if not item_id:
        print(f"No existe '{title}'; nada que cerrar.")
        return
    set_status(item_id, STATUS_DONE)
    print(f"'{title}' movido a Done.")


def decide_action(hora):
    """Decide qué hacer según la hora de Madrid en el modo automático.

    Args:
        hora: Hora del día en Madrid, entero de 0 a 23.

    Returns:
        "create" de 9:00 a 19:59, "done" de 20:00 a 23:59 y "close_previous" de 0:00 a 8:59
        (cierra el daily del día anterior).
    """
    if CREATE_FROM_HOUR <= hora < DONE_FROM_HOUR:
        return "create"
    if hora >= DONE_FROM_HOUR:
        return "done"
    return "close_previous"


def parse_args(argv):
    """Lee los argumentos de línea de comandos.

    Args:
        argv: Lista de argumentos (sin el nombre del programa).

    Returns:
        Namespace con el campo `action` ("auto", "create" o "done").
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--action",
        choices=["auto", "create", "done"],
        default="auto",
        help="auto: decide según la hora de Madrid (9:00-19:59 crea, 20:00-23:59 cierra hoy, "
        "0:00-8:59 cierra el de ayer). create/done: fuerza la acción sobre el daily de hoy "
        "(útil para pruebas manuales).",
    )
    return parser.parse_args(argv)


def main(argv=None):
    """Punto de entrada: decide la acción según la hora de Madrid y la ejecuta.

    Args:
        argv: Argumentos opcionales; si es None se leen de sys.argv.

    Returns:
        Código de salida (0 si correcto).
    """
    args = parse_args(argv if argv is not None else sys.argv[1:])
    now = local_now()
    action = args.action
    if action == "auto":
        action = decide_action(now.hour)

    if action == "create":
        create_daily(now.strftime("%d/%m/%Y"))
    elif action == "done":
        close_daily(now.strftime("%d/%m/%Y"))
    else:
        close_daily((now - timedelta(days=1)).strftime("%d/%m/%Y"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
