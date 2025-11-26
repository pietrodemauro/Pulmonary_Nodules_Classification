#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Nov 18 00:07:19 2025

@author: giuliapacciani
"""

from PIL import Image

# 7 percorsi delle tue immagini
immagini_paths = [
    '/Users/giuliapacciani/Desktop/DATA ANALYSIS, OPTIMIZATION AND DECISION MAKING/Project_data_analysis/Data_Analysis/Classification/Binary_classification/CM_CB_binary.png', '/Users/giuliapacciani/Desktop/DATA ANALYSIS, OPTIMIZATION AND DECISION MAKING/Project_data_analysis/Data_Analysis/Classification/Binary_classification/CM_EBM_binary.png', '/Users/giuliapacciani/Desktop/DATA ANALYSIS, OPTIMIZATION AND DECISION MAKING/Project_data_analysis/Data_Analysis/Classification/Binary_classification/CM_KNN_binary.png',
    '/Users/giuliapacciani/Desktop/DATA ANALYSIS, OPTIMIZATION AND DECISION MAKING/Project_data_analysis/Data_Analysis/Classification/Binary_classification/CM_NN_binary.png', '/Users/giuliapacciani/Desktop/DATA ANALYSIS, OPTIMIZATION AND DECISION MAKING/Project_data_analysis/Data_Analysis/Classification/Binary_classification/CM_RF_binary.png', '/Users/giuliapacciani/Desktop/DATA ANALYSIS, OPTIMIZATION AND DECISION MAKING/Project_data_analysis/Data_Analysis/Classification/Binary_classification/CM_SVM_binary.png',
    '/Users/giuliapacciani/Desktop/DATA ANALYSIS, OPTIMIZATION AND DECISION MAKING/Project_data_analysis/Data_Analysis/Classification/Binary_classification/CM_XGB_binary.png'
]
NUM_IMMAGINI = len(immagini_paths)
COLONNE = 3
RIGHE = 3

# Dimensione TARGET di ogni immagine all'interno della cella.
# Aumentando questi valori, le immagini saranno più grandi.
# Nota: La cella sarà leggermente più grande per includere un minimo margine.
LARGHEZZA_IMMAGINE_DESIDERATA = 700 # Era 600, ora 700 pixel
ALTEZZA_IMMAGINE_DESIDERATA = 500  # Era 450, ora 500 pixel

# Margine minimo desiderato tra le immagini (e dai bordi esterni)
# Questo controlla lo spazio "bianco" tra un'immagine e l'altra.
MARGIN_PIXELS = 10 # 10 pixel di margine tra le immagini

# Calcola le dimensioni effettive della cella, inclusi i margini
LARGHEZZA_CELLA = LARGHEZZA_IMMAGINE_DESIDERATA + (2 * MARGIN_PIXELS)
ALTEZZA_CELLA = ALTEZZA_IMMAGINE_DESIDERATA + (2 * MARGIN_PIXELS)

# Dimensioni totali dell'immagine finale
LARGHEZZA_FINALE = COLONNE * LARGHEZZA_CELLA
ALTEZZA_FINALE = RIGHE * ALTEZZA_CELLA

# 2. Preparazione e Unione
# =========================================================================

# Crea una nuova immagine vuota (sfondo bianco)
immagine_finale = Image.new('RGB', (LARGHEZZA_FINALE, ALTEZZA_FINALE), 'white')

# Itera sulle immagini e incollale nella griglia
for i, path in enumerate(immagini_paths):
    img = Image.open(path)
    
    # Ridimensiona l'immagine mantenendo le proporzioni
    # Si adatta alla dimensione desiderata, ma non la supera
    img.thumbnail((LARGHEZZA_IMMAGINE_DESIDERATA, ALTEZZA_IMMAGINE_DESIDERATA))
    
    # Calcola la posizione (riga e colonna) nella griglia
    riga = i // COLONNE
    colonna = i % COLONNE
    
    # Calcola le coordinate di partenza (angolo superiore sinistro) della cella
    x_cell_start = colonna * LARGHEZZA_CELLA
    y_cell_start = riga * ALTEZZA_CELLA
    
    # Calcola l'offset per centrare l'immagine all'interno della sua cella,
    # tenendo conto del margine fisso
    x_offset_interno = MARGIN_PIXELS + (LARGHEZZA_IMMAGINE_DESIDERATA - img.width) // 2
    y_offset_interno = MARGIN_PIXELS + (ALTEZZA_IMMAGINE_DESIDERATA - img.height) // 2
    
    # Incolla l'immagine
    immagine_finale.paste(img, (x_cell_start + x_offset_interno, y_cell_start + y_offset_interno))

# 3. Salvataggio
# =========================================================================

# Salva il risultato nel formato PNG
immagine_finale.save('report_griglia_3x3_7_immagini_ottimizzato.png')
print(f"Le {NUM_IMMAGINI} immagini sono state unite in una griglia 3x3 (ottimizzata per lo spazio) e salvate come 'report_griglia_3x3_7_immagini_ottimizzato.png'")