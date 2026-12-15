"""Téléchargement des fichiers sources, avec repli sur plusieurs URL."""

from __future__ import annotations

import logging
from pathlib import Path

import requests

log = logging.getLogger(__name__)
USER_AGENT = "FraudLens/0.1 (projet open source de démonstration)"


def download(urls: list[str], dest: Path, timeout: int = 120, force: bool = False) -> str:
    """Télécharge le premier fichier disponible parmi `urls`. Renvoie l'URL utilisée."""
    if dest.exists() and not force:
        log.info("%s déjà présent, téléchargement ignoré", dest.name)
        return "cache"
    dest.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in urls:
        try:
            with requests.get(url, stream=True, timeout=timeout, headers={"User-Agent": USER_AGENT}) as r:
                r.raise_for_status()
                tmp = dest.with_suffix(dest.suffix + ".part")
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                tmp.replace(dest)
            log.info("%s téléchargé depuis %s", dest.name, url)
            return url
        except Exception as e:  # on essaie l'URL suivante
            errors.append(f"{url} : {e}")
            log.warning("Échec %s : %s", url, e)
    raise RuntimeError("Aucune source disponible :\n" + "\n".join(errors))
