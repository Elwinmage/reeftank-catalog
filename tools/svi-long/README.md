# svi-long : vidéo longue (15-30 s) à partir d'une image

N'importe quelle photo et un texte donnent une vidéo, par tranches de 5 s qui s'enchaînent, sans boucle ni image de fin.

Le calcul est fait par **Wan 2.2 I2V A14B + Stable Video Infinity 2.0 Pro**, sur un serveur ComfyUI. Ce dossier se lance depuis n'importe quelle autre machine du réseau. Il n'a besoin que de Python 3.10 ou plus récent, de numpy, de Pillow et de ffmpeg, pas du reste du dépôt.

## Contenu

| Fichier | Où | Rôle |
|---|---|---|
| `install_svi.sh` | serveur ComfyUI | installe les nœuds et télécharge les modèles (~25 Go) |
| `setup.sh` | machine cliente | crée le venv Python (numpy, Pillow) et vérifie ffmpeg |
| `wan-clip` | machine cliente | un clip de 5 s : une image + un prompt |
| `wan_clip.py`, `wan_clip.json` | machine cliente | le programme et les réglages de `wan-clip` (rapide / qualité) |
| `svi-long` | machine cliente | une vidéo longue, par tranches de 5 s enchaînées |
| `svi_long.py` | machine cliente | le programme : construit les workflows, enchaîne les segments, monte la vidéo |
| `assemble_outputs.py` | serveur ComfyUI | refait la vidéo à partir des images gardées par ComfyUI, si la copie cliente est perdue |
| `svi_long.json` | machine cliente | modèles, réglages, et deux scènes d'exemple (`fish_in_coral`, `manta`) |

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

Options de lancement de ComfyUI validées sur une Radeon RX 9060 XT (16 Go) :

```bash
python main.py --listen 0.0.0.0 --reserve-vram 3 --disable-smart-memory --cache-none --disable-mmap --bf16-unet --force-upcast-attention
```

`--bf16-unet` est indispensable sur AMD : en float16, Wan 2.2 déborde et produit des images noires.

ComfyUI doit écouter sur le réseau (`--listen 0.0.0.0`) et le port 8188 doit être ouvert dans le pare-feu. ComfyUI n'a aucune authentification : limite l'accès à ton réseau local, ou passe par un tunnel SSH.

## 2. Machine cliente (une seule fois)

Copie ce dossier, puis :

```bash
./setup.sh
export COMFY_URL=http://192.168.0.66:8188     # or --comfy on each command
./svi-long check                              # nodes and models on the server
```

`check` doit finir par `ready`. Sinon, il liste ce qui manque sur le serveur.

## 3. Un clip de 5 s : `wan-clip`

Le plus simple, et le meilleur rendu : Wan 2.2 transforme une image en clip de 5 s selon un prompt, sans enchaînement.

```bash
./wan-clip --image photo.jpg --prompt "The man walks slowly along the road while a red car passes by. Fixed camera, realistic."
```

La vidéo sort dans `videos/photo/photo-<tirage>.mp4`. Chaque lancement est un nouveau tirage, et les clips s'accumulent dans le dossier, avec leur prompt et leur tirage dans `clip.json` (`--seed N` refait un clip à l'identique).

- **`--quality quality`** : 20 pas sans LoRA d'accélération, plus fidèle et plus détaillé, environ 5 fois plus long. Par défaut, `fast` fait 4 pas avec les LoRA lightx2v.
- **`--resolution 720`** : environ 1280×720, environ deux fois plus long.
- **La photo est gardée entière**, dans son propre format, et remise à environ 832×480 (voir plus bas).
- **`--seconds`** : 5 s par défaut, ce pour quoi Wan est fait. Plus long, la qualité baisse ; c'est alors le rôle de `svi-long`.
- **`--negative "…"`** remplace la liste de ce qu'il faut éviter (dans `wan_clip.json`).
- **`./wan-clip check`** vérifie que le serveur a les nœuds et les modèles.

## 4. Une vidéo longue : `svi-long`

Une photo, un texte, et une phrase `--beat` par tranche de 5 s :

```bash
./svi-long --image photo.jpg \
  --prompt "Realistic footage, fixed camera. A walking man. [BEAT]" \
  --beat "The man walks along the road while a red car passes by." \
  --beat "The man arrives in a little town."
```

Ici, 2 phrases donnent 2 segments, soit environ 10 s. La vidéo sort dans `videos/photo/photo.mp4` : le nom vient de celui de la photo, et tu peux en donner un autre en premier argument (`./svi-long promenade --image photo.jpg …`).

- **N'importe quelle photo, sans recadrage :** la photo est gardée entière, dans son propre format (paysage, portrait, carré). Elle est seulement remise à environ 832×480 pixels, avec des côtés multiples de 16, comme l'exige Wan. Par exemple, 1344×756 devient 848×480. L'orientation EXIF et le profil de couleur sont appliqués. `--resolution 720` vise 1280×720, environ deux fois plus lent. Les formats très éloignés du 16:9 marchent, mais SVI a été entraîné en 832×480.
- **Une phrase par segment :** chaque `--beat` décrit ce qui se passe pendant 5 s, et `[BEAT]` marque l'endroit où elle s'insère dans `--prompt`. Sans `[BEAT]`, elle est ajoutée à la fin. `--seconds N` fixe plutôt une durée : la dernière phrase est alors répétée.
- **Reprendre :** si c'est interrompu, `./svi-long photo` reprend au segment suivant avec les mêmes textes, enregistrés dans `videos/photo/long.json`.
- **Rallonger :** relance la même commande avec une phrase `--beat` de plus : seul le nouveau segment est calculé.
- **Refaire :** `--redo 2` refait le segment 2 (en comptant à partir de 0) et les suivants ; `--redo-all` recommence tout. `--seed N` change le tirage.
- **Vérifier avant de lancer :** `./svi-long plan --image photo.jpg --prompt "…" --beat "…"` affiche la taille de la vidéo et le texte de chaque segment.
- **Plus fluide :** `./svi-long assemble photo --interpolate 32`. `./svi-long assemble photo` refait seulement le montage.
- **Raccords :** un nouveau segment commence par l'image de départ, puis rejoue la fin du précédent. Au montage, le script cherche à chaque raccord l'image qui correspond à la fin du précédent, surtout là où ça bouge, et fond les 3 images communes (`--blend N`, `0` pour aucune). `--overlap N` impose de retirer N images. `--sheets` enregistre une planche par raccord (`join1.png`…).

## 5. Écrire le texte

- **Décris la scène dans `--prompt`, et l'action dans chaque `--beat`.** Garde dans `--prompt` ce qui ne change pas (« Realistic footage, fixed camera », le personnage, le lieu), pour que tout reste cohérent d'un segment à l'autre.
- **Sois précis :** « The man » plutôt que « he », le sens du mouvement (« to the left »), le rythme (« slowly »). Avec un texte vague, le modèle revient à la pose de la photo.
- **Prompt mal suivi :** monte `cfg` à 1,5 (dans `sampling` de `svi_long.json`), en restant entre 1 et 2.
- **Peu de mouvement :** baisse le poids `0.5` du LoRA lightx2v des premiers pas (`loras_high`). Remonte-le si l'image devient floue.
- **Scènes prêtes :** `svi_long.json` contient des textes tout faits, `--scene fish_in_coral` et `--scene manta`.

## Dépannage

- **Segment noir :** le calcul a produit des valeurs invalides (NaN). Le script le détecte, ne garde pas ce segment (le suivant serait noir aussi) et s'arrête avec le code 3, en proposant de relancer avec un autre `--seed`. La relance reprend à ce segment, les précédents sont conservés. Si ça se répète, vérifie que ComfyUI tourne avec `--bf16-unet --force-upcast-attention`, ou passe en `--force-fp32`.
- **Images noires dès le premier segment :** ComfyUI calcule en float16 (`model weight dtype torch.float16` dans son journal) : ajoute `--bf16-unet`.

- **`ComfyUI not reachable` :** le serveur n'est pas joignable. Vérifie `--listen`, le pare-feu et l'adresse dans `COMFY_URL`.
- **`missing node: WanImageToVideoSVIPro` :** relance `install_svi.sh --update-comfy`, puis redémarre ComfyUI.
- **Machine bloquée, GPU à 0 % :** la RAM du serveur est saturée par les deux modèles de 14B. Lance ComfyUI avec `--disable-mmap --disable-smart-memory --cache-none`, ou passe en `QUANT=Q3_K_M`.
- **Dossier de travail :** `--work /autre/dossier` place les vidéos ailleurs que dans `videos/`.

## Refaire une vidéo à partir des images restées sur le serveur

ComfyUI garde une copie des images de chaque segment dans `~/ComfyUI/output/reeftank_long/` (`NOM_s00_00001_.png`…). Si le dossier `videos/` du client est perdu, sur le serveur (venv de ComfyUI actif, qui a numpy et Pillow) :

```bash
python assemble_outputs.py manta --seconds 30
```

Le script prend la dernière version de chaque segment, retire les 5 premières images des segments suivants (image de départ + fin du segment précédent rejouée), s'arrête au premier segment noir et écrit `manta.mp4`. `--interpolate 32` lisse à 32 images/s.
