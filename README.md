# Pandas-on-Spark

## Analisi Scalabile ed Esplorativa dei Dati di Twitch e Gaming

Questo repository contiene il progetto di sperimentazione pratica per il corso di **Big Data Analytics** (A.A. 2025/2026) presso l'**Università degli Studi di Modena e Reggio Emilia**.

Il lavoro descrive la progettazione e la sperimentazione di una pipeline di Big Data Analytics volta all'integrazione e all'analisi distribuita dei dati di vendita dei videogiochi (**Games.csv**) e delle metriche di streaming di Twitch (**Twitch_game_data.csv**), utilizzando il paradigma di calcolo distribuito di **Apache Spark** tramite l'estensione **Pandas-on-Spark**.

### Struttura del Repository

**Spark.py**: Script principale contenente la logica di pre-processing, la definizione della classe AnalyticsAccessor (Extension API) e le routine di analisi e plotting.

**Spark.tex**: Sorgente LaTeX della relazione tecnica finale.

**Games.csv** / **Twitch_game_data.csv**: Dataset sorgenti necessari per l'esecuzione del codice.

### Requisiti di Sistema

Per eseguire lo script, assicurarsi di avere installato:

**Java 8 o superiore** (requisito fondamentale per Apache Spark).

**Python 3.x.**

Librerie Python:

```bash
pip install pyspark numpy matplotlib scipy scikit-learn pandas
```

### Istruzioni per l'Esecuzione

**Clonare il repository**

Eseguire lo script Python:

```bash
python Spark.py
```

**Nota**: Lo script è configurato per girare in modalità locale multi-core (local[*]), sfruttando parallelamente tutti i core disponibili della CPU per i task di Spark.

### Principali Metodologie Implementate

Il codice sfrutta le Extension API di Pandas-on-Spark per creare un'interfaccia personalizzata (analytics), permettendo di eseguire analisi complesse con una sintassi pulita:

**plot_mahalanobis_outliers**: Calcola la covarianza robusta e genera ellissi di tolleranza (contour lines) basate sulla distribuzione chi-quadro.

**plot_comparison_hist**: Confronta le distribuzioni lineari e logaritmiche, calcolando automaticamente lo skewness per validare la riduzione dell'asimmetria.

**plot_genre_grid**: Genera una griglia multivariata segmentata per genere, differenziando i colori tramite tab20 per migliorare la leggibilità.
