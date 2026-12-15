from pathlib import Path
from datetime import datetime
import csv

import cv2
import face_recognition
import numpy as np


# ---------- SETTINGS ----------

BASE = Path(__file__).resolve().parent
FICHIER_ETUDIANTS = BASE / "students.csv"
DOSSIER_VISAGES = BASE / "faces"

CAMERA = 0
SEUIL = 0.50
CONFIRMATIONS = 5  # Require recognition in 5 consecutive frames


# ---------- CSV HELPERS ----------

def lire_csv(chemin):
    with chemin.open("r", encoding="utf-8-sig", newline="") as fichier:
        # Accept comma and semicolon delimiters.
        extrait = fichier.read(4096)
        fichier.seek(0)

        try:
            dialecte = csv.Sniffer().sniff(extrait, delimiters=",;")
        except csv.Error:
            dialecte = csv.excel

        lecteur = csv.DictReader(fichier, dialect=dialecte)

        colonnes = set(lecteur.fieldnames or [])
        if {"name", "folder"} <= colonnes:
            colonne_nom, colonne_dossier = "name", "folder"
        elif {"nom", "dossier"} <= colonnes:
            colonne_nom, colonne_dossier = "nom", "dossier"
        else:
            raise ValueError("students.csv must contain the name and folder columns.")

        return [
            {
                "id": (ligne.get("id") or "").strip(),
                "nom": (ligne[colonne_nom] or "").strip(),
                "dossier": (ligne[colonne_dossier] or "").strip(),
            }
            for ligne in lecteur
            if any((valeur or "").strip() for valeur in ligne.values())
        ]


def ecrire_csv(chemin, colonnes, lignes):
    with chemin.open("w", encoding="utf-8-sig", newline="") as fichier:
        redacteur = csv.DictWriter(fichier, fieldnames=colonnes)
        redacteur.writeheader()
        redacteur.writerows(lignes)


# ---------- STUDENT LIST ----------

def charger_etudiants():
    etudiants = lire_csv(FICHIER_ETUDIANTS)

    if not etudiants:
        raise ValueError("The student list is empty.")

    ids = set()
    dossiers = set()

    for etudiant in etudiants:
        if not etudiant["nom"] or not etudiant["dossier"]:
            raise ValueError("Each student must have a name and a folder.")

        dossier = etudiant["dossier"].casefold()

        if dossier in dossiers:
            raise ValueError("Two students use the same folder.")

        dossiers.add(dossier)

        identifiant = etudiant.get("id", "")

        if identifiant:
            if identifiant in ids:
                raise ValueError("Two students have the same ID.")
            ids.add(identifiant)

    # Assign IDs only where they are missing.
    numero = 1

    for etudiant in etudiants:
        if not etudiant.get("id"):
            while f"{numero:03d}" in ids:
                numero += 1

            etudiant["id"] = f"{numero:03d}"
            ids.add(etudiant["id"])

    # Save IDs for future sessions.
    lignes = [
        {"id": etudiant["id"], "name": etudiant["nom"], "folder": etudiant["dossier"]}
        for etudiant in etudiants
    ]

    ecrire_csv(
        FICHIER_ETUDIANTS,
        ["id", "name", "folder"],
        lignes
    )

    return etudiants


# ---------- FACE ENCODINGS ----------

def charger_signatures(etudiants):
    signatures = []
    ids_signatures = []

    for etudiant in etudiants:
        dossier = DOSSIER_VISAGES / etudiant["dossier"]
        nombre = 0

        if not dossier.is_dir():
            raise ValueError(f"Folder not found: {dossier}")

        for photo in sorted(dossier.iterdir()):
            if photo.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue

            image = face_recognition.load_image_file(str(photo))
            positions = face_recognition.face_locations(image, model="hog")

            # A reference photo must contain exactly one face.
            if len(positions) != 1:
                print(
                    f"Skipped photo: {photo.name} "
                    f"({len(positions)} face(s))."
                )
                continue

            signature = face_recognition.face_encodings(
                image, positions
            )[0]

            signatures.append(signature)
            ids_signatures.append(etudiant["id"])
            nombre += 1

        if nombre == 0:
            raise ValueError(
                f"No usable photo for {etudiant['nom']}."
            )

        print(f"{etudiant['nom']}: {nombre} reference photo(s) loaded.")

    return np.array(signatures), ids_signatures


# ---------- ATTENDANCE SESSION ----------

def main():
    etudiants = charger_etudiants()
    signatures, ids_signatures = charger_signatures(etudiants)

    par_id = {etudiant["id"]: etudiant for etudiant in etudiants}

    camera = cv2.VideoCapture(CAMERA)

    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            "Could not open the webcam. Try CAMERA = 1."
        )

    # Start a new session each time the script runs.
    seance = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    dossier_resultats = BASE / "resultats" / seance
    dossier_resultats.mkdir(parents=True)

    fichier_presences = dossier_resultats / "presences.csv"
    fichier_absences = dossier_resultats / "absences.csv"

    colonnes = ["id", "nom", "date", "heure"]
    presences = {}
    compteurs = {identifiant: 0 for identifiant in par_id}

    fin_normale = False

    print("\nSession started. Press Q to finish.")
    print(f"Results: {dossier_resultats}")

    try:
        ecrire_csv(fichier_presences, colonnes, [])

        while True:
            succes, image = camera.read()

            if not succes:
                raise RuntimeError(
                    "The webcam feed was interrupted. "
                    "Absences will not be calculated."
                )

            # Resize the frame to speed up processing.
            petite = cv2.resize(image, None, fx=0.5, fy=0.5)

            # OpenCV uses BGR, and face_recognition expects RGB.
            rgb = cv2.cvtColor(petite, cv2.COLOR_BGR2RGB)

            positions = face_recognition.face_locations(rgb, model="hog")
            signatures_camera = face_recognition.face_encodings(
                rgb, positions
            )

            reconnus_image = set()

            for position, signature in zip(positions, signatures_camera):
                distances = face_recognition.face_distance(
                    signatures, signature
                )

                meilleur = int(np.argmin(distances))
                nom = "Unknown"
                couleur = (0, 0, 255)

                if distances[meilleur] <= SEUIL:
                    identifiant = ids_signatures[meilleur]
                    reconnus_image.add(identifiant)

                    nom = par_id[identifiant]["nom"]
                    couleur = (0, 255, 0)

                haut, droite, bas, gauche = [
                    coordonnee * 2 for coordonnee in position
                ]

                cv2.rectangle(
                    image, (gauche, haut), (droite, bas), couleur, 2
                )

                cv2.putText(
                    image,
                    nom,
                    (gauche, max(20, haut - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    couleur,
                    2
                )

            for identifiant in par_id:
                if identifiant in reconnus_image:
                    compteurs[identifiant] += 1
                else:
                    compteurs[identifiant] = 0

                if (
                    compteurs[identifiant] >= CONFIRMATIONS
                    and identifiant not in presences
                ):
                    maintenant = datetime.now()

                    presences[identifiant] = {
                        "id": identifiant,
                        "nom": par_id[identifiant]["nom"],
                        "date": maintenant.strftime("%Y-%m-%d"),
                        "heure": maintenant.strftime("%H:%M:%S")
                    }

                    ecrire_csv(
                        fichier_presences,
                        colonnes,
                        presences.values()
                    )

                    print(
                        f"Attendance recorded: "
                        f"{par_id[identifiant]['nom']}"
                    )

            cv2.putText(
                image,
                f"Present: {len(presences)}/{len(etudiants)} | Q: Finish",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.imshow("Attendance Tracker", image)

            touche = cv2.waitKey(1) & 0xFF

            if touche in (ord("q"), ord("Q")):
                fin_normale = True
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()

    # Calculate absences only when the session ends normally.
    if fin_normale:
        ids_absents = set(par_id) - set(presences)
        date = datetime.now().strftime("%Y-%m-%d")

        absences = [
            {
                "id": etudiant["id"],
                "nom": etudiant["nom"],
                "date": date,
                "statut": "Absence pending verification"
            }
            for etudiant in etudiants
            if etudiant["id"] in ids_absents
        ]

        ecrire_csv(
            fichier_absences,
            ["id", "nom", "date", "statut"],
            absences
        )

        print(f"\nPresent: {len(presences)}")
        print(f"Absences to verify: {len(absences)}")
        print(f"Files saved to: {dossier_resultats}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError, csv.Error) as erreur:
        print(f"\nERROR: {erreur}")