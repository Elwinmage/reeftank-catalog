# svi-long : vidéo longue (15-30 s) à partir d'une image

Une image de départ et un prompt donnent une vidéo de 15 à 30 s, sans boucle ni image de fin. Exemple d'usage : un poisson qui nage dans les coraux.

Le calcul est fait par **Wan 2.2 I2V A14B + Stable Video Infinity 2.0 Pro**, sur un serveur ComfyUI. Ce dossier se lance depuis n'importe quelle autre machine du réseau. Il n'a besoin que de Python 3.10 ou plus récent, de numpy, de Pillow et de ffmpeg, pas du reste du dépôt.

## Contenu

| Fichier | Où | Rôle |
|---|---|---|
| `install_svi.sh` | serveur ComfyUI | installe les nœuds et télécharge les modèles (~25 Go) |
| `setup.sh` | machine cliente | crée le venv Python (numpy, Pillow) et vérifie ffmpeg |
| `svi-long` | machine cliente | lanceur : `./svi-long <commande>` |
| `svi_long.py` | machine cliente | le programme : construit les workflows, enchaîne les segments, monte la vidéo |
| `svi_long.json` | machine cliente | modèles, réglages et prompts (scène `fish_in_coral`) |

## 1. Serveur (une seule fois)

Copie `install_svi.sh` sur le serveur, puis lance-le dans l'environnement de ComfyUI :

```bash
distrobox enter comfy            # if ComfyUI runs in a distrobox
./install_svi.sh                 # add --update-comfy if ComfyUI is old
systemctl --user restart comfyui
```

- **Nœuds installés :** ComfyUI-GGUF et ComfyUI-KJNodes (KJNodes fournit `WanImageToVideoSVIPro`).
- **Modèles téléchargés :** Wan 2.2 I2V A14B en GGUF (deux fichiers, pour les premiers et les derniers pas du calcul), les deux LoRA lightx2v 4 pas, les deux LoRA SVI 2.0 Pro, l'encodeur de texte umt5 et le VAE.
- **Relancer :** sans risque, le script saute les fichiers déjà présents et reprend un téléchargement interrompu.
- **Modèles plus légers :** `QUANT=Q3_K_M ./install_svi.sh`, puis mets à jour `high` et `low` dans `svi_long.json`.
- **Installation ailleurs que `~/ComfyUI` :** indique le dossier avec `COMFY_DIR=/chemin/ComfyUI`.

ComfyUI doit écouter sur le réseau (`--listen 0.0.0.0`) et le port 8188 doit être ouvert dans le pare-feu. ComfyUI n'a aucune authentification : limite l'accès à ton réseau local, ou passe par un tunnel SSH.

## 2. Machine cliente (une seule fois)

Copie ce dossier, puis :

```bash
./setup.sh
export COMFY_URL=http://192.168.0.66:8188     # or --comfy on each command
./svi-long check                              # nodes and models on the server
```

`check` doit finir par `ready`. Sinon, il liste ce qui manque sur le serveur.

## 3. Générer une vidéo

```bash
./svi-long plan --seconds 20                                  # segments and prompts
./svi-long run poisson1 --image poisson_corail.png --seconds 20
```

Le résultat est `videos/poisson1/poisson1.mp4`.

- **Découpage :** chaque segment fait 5 s (81 images à 16 images/s) et repart du dernier état du précédent. 20 s donnent 5 segments, 30 s en donnent 7.
- **Raccords :** un nouveau segment commence par l'image de départ, puis rejoue la fin du précédent. Au montage, le script cherche à chaque raccord l'image qui correspond à la fin du segment précédent, et il affiche ce choix (`join 1: goes on after frame 4…`). La recherche porte surtout sur ce qui bouge (le poisson), et les 3 images communes aux deux segments sont fondues de l'un à l'autre (`--blend N` pour en changer, `0` pour aucune). `--overlap N` impose à la place de retirer N images au début de chaque segment. `--sheets` enregistre une planche par raccord (`join1.png`…) : en haut, la fin du segment précédent ; en bas, le début du suivant, avec l'image choisie encadrée en rouge.
- **Image de départ :** de préférence en paysage, proche de 832×480, car SVI est entraîné à ce format. Elle est recadrée au centre. Elle sert d'ancre à tous les segments, donc prends-la de bonne qualité.
- **Reprise :** si c'est interrompu, relance la même commande et elle reprend au segment suivant.
- **Refaire une partie :** `--redo 2` refait le segment 2 (en comptant à partir de 0) et les suivants. `--redo-all` recommence tout.
- **Résultat aléatoire :** chaque lancement donne une vidéo différente. `--seed N` fixe le tirage pour reproduire un résultat.
- **Plus fluide :** `./svi-long assemble poisson1 --interpolate 32` remonte la vidéo à 32 images/s avec ffmpeg.
- **Remonter sans regénérer :** `./svi-long assemble poisson1` refait seulement le montage, à partir des segments déjà produits.

## 4. Le prompt

La scène `fish_in_coral` de `svi_long.json` se compose de deux parties :

- **`prompt` :** la description commune à tous les segments. `[BEAT]` y marque l'endroit où s'insère l'action propre à chaque segment.
- **`beats` :** une action par segment, dans l'ordre. La dernière est réutilisée s'il y a plus de segments que d'actions.

Pour essayer un autre texte sans modifier le fichier :

```bash
./svi-long run test2 --image poisson.png --seconds 15 \
  --prompt "Realistic underwater footage of a reef aquarium, fixed camera. The same clownfish as in the first image swims among the same corals. [BEAT] The coral tentacles sway gently in the current." \
  --beat "The clownfish swims out of the anemone and glides slowly to the right." \
  --beat "The clownfish turns around and swims back towards the anemone." \
  --beat "The clownfish hovers above the anemone, its fins beating gently."
```

Conseils des auteurs de SVI :
- **Sois précis :** nomme l'espèce (« the clownfish ») et décris clairement le mouvement. Avec un prompt vague, le modèle revient à la pose de l'image de départ.
- **Le prompt est mal suivi :** monte `cfg` à 1,5 (dans `sampling`). Reste entre 1 et 2.
- **Le poisson bouge peu :** baisse le poids `0.5` du LoRA lightx2v des premiers pas (`loras_high`). Remonte-le si l'image devient floue.

## Dépannage

- **`ComfyUI not reachable` :** le serveur n'est pas joignable. Vérifie `--listen`, le pare-feu et l'adresse dans `COMFY_URL`.
- **`missing node: WanImageToVideoSVIPro` :** relance `install_svi.sh --update-comfy`, puis redémarre ComfyUI.
- **Machine bloquée, GPU à 0 % :** la RAM du serveur est saturée par les deux modèles de 14B. Lance ComfyUI avec `--disable-mmap --disable-smart-memory --cache-none`, ou passe en `QUANT=Q3_K_M`.
- **Dossier de travail :** `--work /autre/dossier` place les vidéos ailleurs que dans `videos/`.
