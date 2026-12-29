#!/bin/bash
# Uso:  ./prova.sh [versione]
#   versione = global | tiled | regtiled | cfame | cfamo   (codice con la correzione della massa)
#              naive (default) | tiled_basic_halo | tiled_basic_no_halo | tiled_cfame | tiled_cfamo  (codice del corso)
# Compila la versione scelta, la esegue e confronta l'md5 con quello di riferimento.

VERSIONE=${1:-naive}
MD5_RIFERIMENTO="0a966233db4249fb64be2e27efd36044"   # output di riferimento (GPU) del docente
# CfAMo adds the flows in a different order (different rounding): its reference
# is the output of the CfAMo version of the course material.
case "$VERSIONE" in
  global|tiled|regtiled|cfame) MD5_RIFERIMENTO="cee3de44ebe7a73c07c637b25ce7b3bc" ;;
  cfamo)                       MD5_RIFERIMENTO="6e020ae2eec5d8bc595077626567b424" ;;
  tiled_cfamo)                 MD5_RIFERIMENTO="2bf35fd35582f7ed7e8a68917e591eeb" ;;
esac

cd "$(dirname "$0")" || exit 1

echo "=== 1/3  Compilo: $VERSIONE"
make "sciara-fv2_$VERSIONE" || { echo "ERRORE DI COMPILAZIONE"; exit 1; }

echo "=== 2/3  Eseguo (circa 2 minuti, il programma non stampa nulla finche' non finisce)"
make "run_$VERSIONE" | tail -3

OUT=$(ls -t data/2006/output_${VERSIONE}_2006_*_Temperature.asc 2>/dev/null | head -1)
echo "=== 3/3  Controllo il risultato ($OUT)"
[ -z "$OUT" ] && { echo "Nessun file di output trovato"; exit 1; }
MD5=$(md5sum "$OUT" | cut -d' ' -f1)
echo "md5 ottenuto:    $MD5"
echo "md5 riferimento: $MD5_RIFERIMENTO"
if [ "$MD5" = "$MD5_RIFERIMENTO" ]; then
    echo ">>> OK: il risultato e' CORRETTO"
else
    echo ">>> DIVERSO: il risultato NON coincide"
fi
