# ============================================================================
# ANÁLISIS DE TEXT MINING PARA PUBMED
# Autores: Leal-Mercado L y Gutiérrez-Miceli FA
# Cultivos: Maíz, Frijol, Calabaza, Jitomate, Chile, Aguacate, Jamaica
# ============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import networkx as nx
from Bio import Entrez
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.decomposition import LatentDirichletAllocation, PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans, DBSCAN
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, SnowballStemmer
from nltk.tokenize import word_tokenize
from nltk import pos_tag
from nltk.chunk import ne_chunk
import re
import time
from collections import Counter, defaultdict
import warnings
warnings.filterwarnings('ignore')
import seaborn as sns
from wordcloud import WordCloud
from typing import List, Dict, Tuple, Set
import itertools
from datetime import datetime
import json
import csv
import os
from matplotlib.colors import LinearSegmentedColormap, to_hex
from matplotlib.patches import Patch, FancyBboxPatch
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches

# ============================================================================
# CONFIGURACIÓN INICIAL Y DESCARGAS
# ============================================================================

def setup_nltk():
    """Configura y descarga recursos necesarios de NLTK"""
    resources = ['stopwords', 'wordnet', 'omw-ene', 'punkt', 'averaged_perceptron_tagger', 'maxent_ne_chunker', 'words']
    
    for resource in resources:
        try:
            nltk.download(resource, quiet=True)
        except:
            print(f"⚠️ No se pudo descargar {resource}, continuando...")

# Ejecutar configuración
setup_nltk()

# Configurar email para PubMed (OBLIGATORIO - cambia esto)
Entrez.email = "tu.email@universidad.edu"  # ⚠️ CAMBIA ESTO POR TU EMAIL REAL

# ============================================================================
# CONFIGURACIÓN DE PARÁMETROS
# ============================================================================

# Autores específicos a investigar
AUTORES = [
    "Leal-Mercado L",
    "Gutiérrez-Miceli FA"
]

# Lista completa de cultivos en español e inglés
CULTIVOS = {
    'maíz': ['maize', 'corn', 'zea mays', 'maíz', 'maiz', 'elote'],
    'frijol': ['bean', 'frijol', 'phaseolus', 'judía', 'alubia', 'poroto'],
    'calabaza': ['squash', 'calabaza', 'cucurbita', 'zapallo', 'ayote', 'pumpkin'],
    'jitomate': ['tomato', 'jitomate', 'tomate', 'solanum lycopersicum', 'lycopersicon'],
    'chile': ['chili', 'chile', 'pepper', 'capsicum', 'ají', 'pimiento', 'hot pepper'],
    'aguacate': ['avocado', 'aguacate', 'persea americana', 'palta'],
    'jamaica': ['hibiscus', 'jamaica', 'hibiscus sabdariffa', 'roselle', 'flor de jamaica', 'sorrel']
}

# Palabras clave adicionales relacionadas con agricultura
PALABRAS_CLAVE_AGRICULTURA = [
    'cultivation', 'crop', 'yield', 'production', 'growth', 'plant',
    'soil', 'fertilizer', 'irrigation', 'disease', 'pest', 'resistance',
    'genetic', 'breeding', 'variety', 'cultivar', 'organic', 'sustainable',
    'agriculture', 'agroforestry', 'nutrition', 'quality', 'postharvest',
    'biotechnology', 'molecular', 'genomics', 'transcriptomics'
]

# ============================================================================
# FUNCIONES DE BÚSQUEDA EN PUBMED
# ============================================================================

def construir_query_pubmed(autor: str, años: Tuple[int, int] = (2000, 2024)) -> str:
    """
    Construye una query optimizada para PubMed
    
    Args:
        autor: Nombre del autor en formato "Apellido Inicial"
        años: Rango de años a buscar
        
    Returns:
        Query formateada para PubMed
    """
    # Construir query para cultivos
    terminos_cultivos = []
    for cultivo, variantes in CULTIVOS.items():
        for variante in variantes:
            terminos_cultivos.append(f'"{variante}"[Title/Abstract]')
    
    query_cultivos = ' OR '.join(terminos_cultivos[:10])  # Limitar para evitar queries muy largas
    
    # Query completa
    query = f'({autor}[Author]) AND ({query_cultivos})'
    
    # Filtrar por año si se especifica
    if años:
        query += f' AND ({años[0]}:{años[1]}[Date - Publication])'
    
    return query

def buscar_articulos_autor(autor: str, max_results: int = 200) -> List[Dict]:
    """
    Busca artículos de un autor específico en PubMed
    
    Args:
        autor: Nombre del autor
        max_results: Máximo número de resultados
        
    Returns:
        Lista de diccionarios con información de los artículos
    """
    print(f"\n{'='*60}")
    print(f"🔍 BUSCANDO ARTÍCULOS PARA: {autor}")
    print(f"{'='*60}")
    
    try:
        # Construir query
        query = construir_query_pubmed(autor)
        print(f"📋 Query PubMed: {query[:150]}...")
        
        # Buscar IDs de artículos
        handle = Entrez.esearch(
            db="pubmed",
            term=query,
            retmax=max_results,
            usehistory="y"
        )
        record = Entrez.read(handle)
        handle.close()
        
        ids = record["IdList"]
        total_encontrados = int(record["Count"])
        
        print(f"📊 IDs encontrados: {len(ids)}")
        print(f"📈 Total en PubMed: {total_encontrados}")
        
        if not ids:
            return []
        
        # Obtener detalles en lotes para evitar timeout
        batch_size = 50
        todos_articulos = []
        
        for i in range(0, len(ids), batch_size):
            batch_ids = ids[i:i + batch_size]
            print(f"📥 Procesando lote {i//batch_size + 1}/{(len(ids)-1)//batch_size + 1} ({len(batch_ids)} artículos)")
            
            try:
                handle = Entrez.efetch(
                    db="pubmed",
                    id=batch_ids,
                    rettype="xml",
                    retmode="xml"
                )
                articles = Entrez.read(handle)['PubmedArticle']
                handle.close()
                
                for article in articles:
                    try:
                        articulo_procesado = procesar_articulo_xml(article, autor)
                        if articulo_procesado:
                            todos_articulos.append(articulo_procesado)
                    except Exception as e:
                        print(f"   ⚠️ Error procesando artículo: {e}")
                        continue
                
                # Pausa por cortesía a PubMed
                if i + batch_size < len(ids):
                    time.sleep(0.5)
                    
            except Exception as e:
                print(f"   ❌ Error en lote {i//batch_size + 1}: {e}")
                continue
        
        print(f"✅ Artículos procesados exitosamente: {len(todos_articulos)}")
        return todos_articulos
        
    except Exception as e:
        print(f"❌ ERROR en búsqueda para {autor}: {str(e)}")
        return []

def procesar_articulo_xml(article: Dict, autor_principal: str) -> Dict:
    """
    Procesa un artículo XML de PubMed
    
    Args:
        article: Artículo en formato XML parseado
        autor_principal: Autor principal de la búsqueda
        
    Returns:
        Diccionario con información estructurada del artículo
    """
    try:
        # Extraer información básica
        medline_citation = article['MedlineCitation']
        artículo_info = medline_citation['Article']
        
        # PMID
        pmid = str(medline_citation['PMID'])
        
        # Título
        titulo = str(artículo_info.get('ArticleTitle', ''))
        
        # Abstract
        abstract_text = []
        if 'Abstract' in artículo_info:
            abstract = artículo_info['Abstract'].get('AbstractText', [])
            if isinstance(abstract, list):
                for section in abstract:
                    if hasattr(section, '__dict__') and 'attributes' in section.__dict__:
                        # Con etiquetas de sección
                        label = section.attributes.get('Label', '')
                        text = str(section)
                        if label:
                            abstract_text.append(f"{label}: {text}")
                        else:
                            abstract_text.append(text)
                    else:
                        # Sin etiquetas
                        abstract_text.append(str(section))
            else:
                abstract_text.append(str(abstract))
        
        abstract = ' '.join(abstract_text)
        
        # Año de publicación
        year = ""
        pub_date = artículo_info.get('Journal', {}).get('JournalIssue', {}).get('PubDate', {})
        if 'Year' in pub_date:
            year = str(pub_date['Year'])
        elif 'MedlineDate' in pub_date:
            # Intentar extraer año de MedlineDate
            medline_date = str(pub_date['MedlineDate'])
            match = re.search(r'\d{4}', medline_date)
            if match:
                year = match.group()
        
        # Autores
        autores = []
        autor_list = artículo_info.get('AuthorList', [])
        for autor in autor_list:
            if 'LastName' in autor and 'ForeName' in autor:
                autores.append(f"{autor['LastName']} {autor['ForeName']}")
            elif 'LastName' in autor:
                autores.append(autor['LastName'])
            elif 'CollectiveName' in autor:
                autores.append(autor['CollectiveName'])
        
        # Revista
        revista = ""
        if 'Journal' in artículo_info:
            revista = artículo_info['Journal'].get('Title', '')
        
        # DOI
        doi = ""
        article_id_list = artículo_info.get('ELocationID', [])
        if isinstance(article_id_list, list):
            for id_item in article_id_list:
                if hasattr(id_item, 'attributes') and id_item.attributes.get('EIdType') == 'doi':
                    doi = str(id_item)
        
        # Palabras clave MeSH
        mesh_terms = []
        if 'MeshHeadingList' in medline_citation:
            for mesh in medline_citation['MeshHeadingList']:
                if 'DescriptorName' in mesh:
                    mesh_terms.append(str(mesh['DescriptorName']))
        
        # Tipo de artículo
        publication_type = []
        if 'PublicationTypeList' in artículo_info:
            for pt in artículo_info['PublicationTypeList']:
                publication_type.append(str(pt))
        
        # Crear diccionario con toda la información
        articulo_data = {
            'pmid': pmid,
            'doi': doi,
            'titulo': titulo,
            'abstract': abstract,
            'texto_completo': f"{titulo}. {abstract}",
            'year': year,
            'autores': '; '.join(autores),
            'autor_principal': autor_principal,
            'revista': revista,
            'mesh_terms': '; '.join(mesh_terms),
            'publication_type': '; '.join(publication_type),
            'fecha_consulta': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        return articulo_data
        
    except Exception as e:
        print(f"   ⚠️ Error procesando artículo XML: {e}")
        return None

# ============================================================================
# FUNCIONES DE PROCESAMIENTO DE TEXTO
# ============================================================================

class TextProcessor:
    """Procesador de texto para análisis de minería de texto"""
    
    def __init__(self, idioma: str = 'es'):
        self.idioma = idioma
        self.stopwords = self._cargar_stopwords()
        self.lemmatizer = WordNetLemmatizer()
        self.stemmer = SnowballStemmer('spanish' if idioma == 'es' else 'english')
        
    def _cargar_stopwords(self) -> Set[str]:
        """Carga stopwords en múltiples idiomas"""
        stopwords_set = set()
        
        # Español
        try:
            stopwords_set.update(stopwords.words('spanish'))
        except:
            pass
        
        # Inglés
        try:
            stopwords_set.update(stopwords.words('english'))
        except:
            pass
        
        # Palabras específicas del dominio a remover
        palabras_dominio = [
            'background', 'methods', 'results', 'conclusion', 'conclusions',
            'objective', 'aim', 'study', 'research', 'paper', 'article',
            'abstract', 'introduction', 'methodology', 'discussion',
            'purpose', 'aims', 'studies', 'researches', 'papers', 'articles',
            'method', 'result', 'findings', 'data', 'analysis', 'significant',
            'figure', 'table', 'fig', 'tab', 'p', 'pp', 'et', 'al', 'vs',
            'using', 'used', 'use', 'show', 'showed', 'shown', 'found',
            'investigate', 'investigated', 'examined', 'evaluated', 'assessed'
        ]
        
        stopwords_set.update(palabras_dominio)
        
        return stopwords_set
    
    def limpiar_texto(self, texto: str) -> str:
        """Limpia y normaliza el texto"""
        if not isinstance(texto, str):
            return ""
        
        # Convertir a minúsculas
        texto = texto.lower()
        
        # Remover URLs
        texto = re.sub(r'https?://\S+|www\.\S+', '', texto)
        
        # Remover emails
        texto = re.sub(r'\S+@\S+', '', texto)
        
        # Remover números (opcional, comentado)
        # texto = re.sub(r'\d+', '', texto)
        
        # Remover caracteres especiales pero mantener letras con acentos
        texto = re.sub(r'[^a-záéíóúñü\s\.\,\;\:\-\+\(\)\[\]\{\}]', ' ', texto)
        
        # Remover espacios múltiples
        texto = re.sub(r'\s+', ' ', texto).strip()
        
        return texto
    
    def tokenizar(self, texto: str) -> List[str]:
        """Tokeniza el texto"""
        return word_tokenize(texto, language='spanish' if self.idioma == 'es' else 'english')
    
    def lematizar(self, tokens: List[str]) -> List[str]:
        """Lematiza los tokens"""
        return [self.lemmatizer.lemmatize(token) for token in tokens]
    
    def stemmizar(self, tokens: List[str]) -> List[str]:
        """Aplica stemming a los tokens"""
        return [self.stemmer.stem(token) for token in tokens]
    
    def filtrar_stopwords(self, tokens: List[str]) -> List[str]:
        """Filtra stopwords de los tokens"""
        return [token for token in tokens if token not in self.stopwords and len(token) > 2]
    
    def procesar_texto(self, texto: str, usar_stemming: bool = False) -> str:
        """Procesa el texto completo"""
        texto_limpio = self.limpiar_texto(texto)
        tokens = self.tokenizar(texto_limpio)
        tokens_filtrados = self.filtrar_stopwords(tokens)
        
        if usar_stemming:
            tokens_procesados = self.stemmizar(tokens_filtrados)
        else:
            tokens_procesados = self.lematizar(tokens_filtrados)
        
        return ' '.join(tokens_procesados)
    
    def extraer_entidades_nombradas(self, texto: str) -> List[str]:
        """Extrae entidades nombradas del texto"""
        try:
            tokens = word_tokenize(texto)
            tagged = pos_tag(tokens)
            entities = ne_chunk(tagged)
            
            entidades = []
            for entity in entities:
                if hasattr(entity, 'label'):
                    entidad_texto = ' '.join([word for word, tag in entity.leaves()])
                    entidades.append(f"{entity.label()}: {entidad_texto}")
            
            return entidades
        except:
            return []

# ============================================================================
# ANÁLISIS DE CULTIVOS
# ============================================================================

class CultivoAnalyzer:
    """Analizador de menciones de cultivos en los textos"""
    
    def __init__(self):
        self.cultivos = CULTIVOS
        self.procesador = TextProcessor()
        
    def detectar_cultivos(self, texto: str) -> Dict[str, List[str]]:
        """
        Detecta cultivos mencionados en el texto
        
        Returns:
            Dict con {'cultivos': lista, 'terminos': lista de términos específicos}
        """
        if not texto:
            return {'cultivos': [], 'terminos': []}
        
        texto_lower = texto.lower()
        cultivos_encontrados = set()
        terminos_especificos = []
        
        for cultivo, variantes in self.cultivos.items():
            for variante in variantes:
                # Buscar variante como palabra completa
                pattern = r'\b' + re.escape(variante.lower()) + r'\b'
                if re.search(pattern, texto_lower):
                    cultivos_encontrados.add(cultivo)
                    terminos_especificos.append(variante)
        
        return {
            'cultivos': list(cultivos_encontrados),
            'terminos': terminos_especificos
        }
    
    def calcular_frecuencia_cultivos(self, articulos_df: pd.DataFrame) -> pd.DataFrame:
        """Calcula la frecuencia de cultivos en los artículos"""
        frecuencia = Counter()
        articulos_por_cultivo = defaultdict(list)
        
        for idx, row in articulos_df.iterrows():
            deteccion = self.detectar_cultivos(row['texto_completo'])
            for cultivo in deteccion['cultivos']:
                frecuencia[cultivo] += 1
                articulos_por_cultivo[cultivo].append(row['pmid'])
        
        # Crear DataFrame de frecuencia
        df_frecuencia = pd.DataFrame(
            frecuencia.items(),
            columns=['Cultivo', 'Frecuencia']
        ).sort_values('Frecuencia', ascending=False)
        
        # Calcular porcentaje
        total = len(articulos_df)
        df_frecuencia['Porcentaje'] = (df_frecuencia['Frecuencia'] / total * 100).round(2)
        
        return df_frecuencia
    
    def crear_matriz_cultivos(self, articulos_df: pd.DataFrame) -> pd.DataFrame:
        """Crea matriz de co-ocurrencia de cultivos"""
        # Inicializar matriz
        cultivos_lista = list(self.cultivos.keys())
        n = len(cultivos_lista)
        matriz = np.zeros((n, n), dtype=int)
        
        # Contar co-ocurrencias
        for idx, row in articulos_df.iterrows():
            deteccion = self.detectar_cultivos(row['texto_completo'])
            cultivos_articulo = deteccion['cultivos']
            
            for i, cultivo1 in enumerate(cultivos_lista):
                for j, cultivo2 in enumerate(cultivos_lista):
                    if i <= j and cultivo1 in cultivos_articulo and cultivo2 in cultivos_articulo:
                        matriz[i, j] += 1
                        if i != j:
                            matriz[j, i] += 1
        
        # Crear DataFrame
        df_matriz = pd.DataFrame(
            matriz,
            index=cultivos_lista,
            columns=cultivos_lista
        )
        
        return df_matriz

# ============================================================================
# ANÁLISIS DE SIMILITUD Y GRAFO
# ============================================================================

class AnalizadorSimilitud:
    """Analizador de similitud entre documentos"""
    
    def __init__(self):
        self.procesador = TextProcessor()
        self.vectorizer = None
        self.tfidf_matrix = None
        
    def vectorizar_documentos(self, documentos: List[str], usar_tfidf: bool = True):
        """Vectoriza los documentos usando TF-IDF o CountVectorizer"""
        
        # Procesar textos
        documentos_procesados = [self.procesador.procesar_texto(doc) for doc in documentos]
        
        if usar_tfidf:
            self.vectorizer = TfidfVectorizer(
                max_features=1000,
                min_df=2,
                max_df=0.8,
                ngram_range=(1, 2),
                stop_words=list(self.procesador.stopwords)
            )
        else:
            self.vectorizer = CountVectorizer(
                max_features=1000,
                min_df=2,
                max_df=0.8,
                ngram_range=(1, 2),
                stop_words=list(self.procesador.stopwords)
            )
        
        self.tfidf_matrix = self.vectorizer.fit_transform(documentos_procesados)
        
        return self.tfidf_matrix
    
    def calcular_similitud_coseno(self) -> np.ndarray:
        """Calcula matriz de similitud coseno"""
        if self.tfidf_matrix is None:
            raise ValueError("Primero debe vectorizar los documentos")
        
        return cosine_similarity(self.tfidf_matrix)
    
    def obtener_palabras_clave(self, top_n: int = 20) -> pd.DataFrame:
        """Obtiene las palabras clave más importantes"""
        if self.vectorizer is None or self.tfidf_matrix is None:
            raise ValueError("Primero debe vectorizar los documentos")
        
        feature_names = self.vectorizer.get_feature_names_out()
        
        # Sumar scores por palabra
        suma_scores = np.array(self.tfidf_matrix.sum(axis=0)).flatten()
        
        # Crear DataFrame
        df_palabras = pd.DataFrame({
            'Palabra': feature_names,
            'Score': suma_scores
        }).sort_values('Score', ascending=False).head(top_n)
        
        return df_palabras
    
    def crear_grafo_similitud(self, 
                             articulos_df: pd.DataFrame, 
                             umbral_similitud: float = 0.15) -> nx.Graph:
        """Crea grafo de similitud entre artículos"""
        
        # Vectorizar documentos
        documentos = articulos_df['texto_completo'].tolist()
        self.vectorizar_documentos(documentos)
        
        # Calcular similitud
        similitud_matrix = self.calcular_similitud_coseno()
        
        # Crear grafo
        G = nx.Graph()
        
        # Añadir nodos
        for idx, row in articulos_df.iterrows():
            # Detectar cultivos
            analyzer = CultivoAnalyzer()
            deteccion = analyzer.detectar_cultivos(row['texto_completo'])
            cultivos = deteccion['cultivos']
            cultivo_principal = cultivos[0] if cultivos else 'General'
            
            # Crear etiqueta
            autor_iniciales = ''.join([palabra[0] for palabra in row['autor_principal'].split() if palabra])
            etiqueta = f"{autor_iniciales[:3]}({row['year']})\n{cultivo_principal[:8]}"
            
            # Añadir nodo
            G.add_node(
                row['pmid'],
                titulo=row['titulo'][:50] + '...' if len(row['titulo']) > 50 else row['titulo'],
                autor=row['autor_principal'],
                year=row['year'],
                cultivo_principal=cultivo_principal,
                cultivos=', '.join(cultivos),
                etiqueta=etiqueta,
                tamaño=min(800, len(row['texto_completo']) / 15)
            )
        
        # Añadir aristas
        n = len(articulos_df)
        for i in range(n):
            for j in range(i + 1, n):
                similitud = similitud_matrix[i, j]
                if similitud > umbral_similitud:
                    pmid_i = articulos_df.iloc[i]['pmid']
                    pmid_j = articulos_df.iloc[j]['pmid']
                    
                    G.add_edge(
                        pmid_i,
                        pmid_j,
                        weight=float(similitud),
                        grosor=similitud * 4
                    )
        
        return G

# ============================================================================
# VISUALIZACIONES
# ============================================================================

class Visualizador:
    """Clase para crear visualizaciones del análisis"""
    
    def __init__(self):
        # Configurar estilo
        plt.style.use('seaborn-v0_8-darkgrid')
        self.colores_cultivos = self._crear_paleta_cultivos()
        
    def _crear_paleta_cultivos(self) -> Dict[str, str]:
        """Crea paleta de colores para los cultivos"""
        return {
            'maíz': '#FFD700',      # Amarillo dorado
            'frijol': '#8B4513',    # Marrón silla
            'calabaza': '#FF8C00',   # Naranja oscuro
            'jitomate': '#FF0000',   # Rojo
            'chile': '#32CD32',      # Verde lima
            'aguacate': '#228B22',   # Verde bosque
            'jamaica': '#800080',    # Morado
            'General': '#A9A9A9'     # Gris
        }
    
    def crear_grafo_visual(self, G: nx.Graph, titulo: str = "Red de Artículos") -> plt.Figure:
        """Crea visualización del grafo de similitud"""
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10), gridspec_kw={'width_ratios': [3, 1]})
        
        # Configurar posicionamiento
        pos = nx.spring_layout(G, k=2, iterations=100, seed=42)
        
        # --- PANEL IZQUIERDO: Grafo principal ---
        # Dibujar aristas
        if G.edges():
            edges = list(G.edges())
            weights = [G[u][v]['grosor'] for u, v in edges]
            nx.draw_networkx_edges(
                G, pos,
                edgelist=edges,
                width=[w/2 for w in weights],
                alpha=0.4,
                edge_color='#666666',
                ax=ax1
            )
        
        # Dibujar nodos por autor
        autores = list(set([G.nodes[n]['autor'] for n in G.nodes()]))
        colores_autores = plt.cm.Set2(np.linspace(0, 1, len(autores)))
        
        for i, autor in enumerate(autores):
            nodos_autor = [n for n in G.nodes() if G.nodes[n]['autor'] == autor]
            
            if not nodos_autor:
                continue
            
            # Colores por cultivo principal
            colores_nodos = []
            for n in nodos_autor:
                cultivo = G.nodes[n]['cultivo_principal']
                colores_nodos.append(self.colores_cultivos.get(cultivo, '#A9A9A9'))
            
            # Tamaños
            tamanos = [G.nodes[n]['tamaño'] for n in nodos_autor]
            
            # Dibujar nodos
            nx.draw_networkx_nodes(
                G, pos,
                nodelist=nodos_autor,
                node_color=colores_nodos,
                node_size=tamanos,
                edgecolors=colores_autores[i],
                linewidths=2,
                ax=ax1
            )
        
        # Etiquetas
        labels = {n: G.nodes[n]['etiqueta'] for n in G.nodes()}
        nx.draw_networkx_labels(
            G, pos,
            labels=labels,
            font_size=8,
            font_weight='bold',
            ax=ax1
        )
        
        ax1.set_title("Red de Similitud entre Artículos", fontsize=14, fontweight='bold')
        ax1.axis('off')
        
        # --- PANEL DERECHO: Leyenda y estadísticas ---
        ax2.axis('off')
        ax2.set_xlim(0, 1)
        ax2.set_ylim(0, 1)
        
        # Título del panel
        ax2.text(0.5, 0.95, "LEYENDA", 
                fontsize=12, fontweight='bold', 
                ha='center', va='center')
        
        # Estadísticas
        stats_text = (
            f"Estadísticas del Grafo:\n"
            f"• Nodos: {len(G.nodes())}\n"
            f"• Aristas: {len(G.edges())}\n"
            f"• Densidad: {nx.density(G):.3f}\n"
            f"• Componentes conexas: {nx.number_connected_components(G)}"
        )
        
        ax2.text(0.1, 0.85, stats_text, 
                fontsize=10, 
                va='top',
                bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray", alpha=0.5))
        
        # Leyenda de autores
        ax2.text(0.1, 0.65, "Autores:", fontsize=10, fontweight='bold')
        for i, autor in enumerate(autores):
            ax2.plot([0.1], [0.6 - i*0.05], 'o', 
                    markersize=10,
                    markeredgecolor=colores_autores[i],
                    markerfacecolor='white',
                    transform=ax2.transAxes)
            ax2.text(0.15, 0.6 - i*0.05, autor, 
                    fontsize=9,
                    transform=ax2.transAxes,
                    va='center')
        
        # Leyenda de cultivos
        ax2.text(0.1, 0.35, "Cultivos:", fontsize=10, fontweight='bold')
        cultivos_presentes = list(set([G.nodes[n]['cultivo_principal'] for n in G.nodes()]))
        
        for i, cultivo in enumerate(cultivos_presentes):
            color = self.colores_cultivos.get(cultivo, '#A9A9A9')
            ax2.plot([0.1], [0.3 - i*0.05], 'o', 
                    markersize=10,
                    markerfacecolor=color,
                    transform=ax2.transAxes)
            ax2.text(0.15, 0.3 - i*0.05, cultivo, 
                    fontsize=9,
                    transform=ax2.transAxes,
                    va='center')
        
        # Información adicional
        info_text = (
            "Interpretación:\n"
            "• Nodos = Artículos científicos\n"
            "• Aristas = Similitud temática\n"
            "• Color = Cultivo principal\n"
            "• Borde = Autor\n"
            "• Tamaño = Longitud del texto"
        )
        
        ax2.text(0.1, 0.1, info_text, 
                fontsize=8, 
                style='italic',
                va='top',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.3))
        
        plt.suptitle(titulo, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        return fig
    
    def crear_wordcloud(self, textos: List[str], titulo: str = "Nube de Palabras") -> plt.Figure:
        """Crea nube de palabras"""
        
        # Combinar textos
        texto_completo = ' '.join(textos)
        
        # Procesar texto
        procesador = TextProcessor()
        texto_procesado = procesador.procesar_texto(texto_completo)
        
        # Crear wordcloud
        wordcloud = WordCloud(
            width=800,
            height=400,
            background_color='white',
            max_words=100,
            contour_width=1,
            contour_color='steelblue',
            colormap='viridis'
        ).generate(texto_procesado)
        
        # Crear figura
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis('off')
        ax.set_title(titulo, fontsize=14, fontweight='bold')
        
        return fig
    
    def crear_heatmap_cultivos(self, matriz_cultivos: pd.DataFrame) -> plt.Figure:
        """Crea heatmap de co-ocurrencia de cultivos"""
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Crear máscara para triángulo superior
        mask = np.triu(np.ones_like(matriz_cultivos, dtype=bool))
        
        # Crear heatmap
        sns.heatmap(
            matriz_cultivos,
            mask=mask,
            cmap='YlOrRd',
            annot=True,
            fmt='d',
            linewidths=0.5,
            square=True,
            cbar_kws={'shrink': 0.8},
            ax=ax
        )
        
        ax.set_title('Co-ocurrencia de Cultivos en los Artículos', 
                    fontsize=14, fontweight='bold')
        ax.set_xlabel('Cultivo')
        ax.set_ylabel('Cultivo')
        
        plt.tight_layout()
        
        return fig
    
    def crear_barplot_frecuencia(self, df_frecuencia: pd.DataFrame) -> plt.Figure:
        """Crea gráfico de barras de frecuencia de cultivos"""
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Ordenar por frecuencia
        df_sorted = df_frecuencia.sort_values('Frecuencia', ascending=True)
        
        # Crear barras
        bars = ax.barh(
            df_sorted['Cultivo'],
            df_sorted['Frecuencia'],
            color=[self.colores_cultivos.get(c, '#A9A9A9') for c in df_sorted['Cultivo']],
            edgecolor='black',
            linewidth=0.5
        )
        
        # Añadir etiquetas
        for i, (bar, porcentaje) in enumerate(zip(bars, df_sorted['Porcentaje'])):
            width = bar.get_width()
            ax.text(
                width + 0.1,
                bar.get_y() + bar.get_height()/2,
                f'{int(width)} ({porcentaje}%)',
                va='center',
                fontsize=9
            )
        
        ax.set_xlabel('Número de Artículos')
        ax.set_title('Frecuencia de Cultivos en las Publicaciones', 
                    fontsize=14, fontweight='bold')
        ax