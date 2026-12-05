# TCC — Projeções Demográficas Municipais

Dashboard interativo para análise de indicadores censitários e projeção populacional de municípios brasileiros. O projeto combina notebooks experimentais, processamento em Python, modelos de regressão e uma interface desenvolvida em Streamlit.

**Repositório:** [github.com/LuanLindolfo/tcc](https://github.com/LuanLindolfo/tcc)

## Visão geral

O projeto utiliza dados dos Censos de 1991, 2000, 2010 e 2022 para:

- Processar indicadores sociais e populacionais por município.
- Comparar indicadores históricos e seus formatos normalizados.
- Treinar modelos de aprendizado de máquina.
- Projetar cenários populacionais para 2030 e 2040.
- Disponibilizar os resultados em uma interface interativa.
- Exportar os dados em formatos CSV e Parquet.

A maior parte do projeto está concentrada em notebooks Jupyter e scripts voltados à experimentação acadêmica.

## Stacks utilizadas

| Categoria | Tecnologias |
|---|---|
| Linguagem | Python |
| Interface | Streamlit |
| Ciência de dados | Pandas, NumPy |
| Machine Learning | scikit-learn, XGBoost |
| Séries temporais | Statsmodels |
| Redes neurais | MLPRegressor |
| Visualização | Plotly, Matplotlib |
| Dados | CSV e Parquet |
| Inteligência artificial | Google Generative AI |
| Ambiente | VS Code Dev Containers, Docker |
| Experimentos | Jupyter Notebook |

### Principais dependências

```text
streamlit>=1.36.0
pandas>=2.0.0
pyarrow>=14.0.0
plotly>=5.18.0
scikit-learn>=1.4.0
xgboost>=2.0.0
joblib>=1.3.0
google-generativeai>=0.5.0
requests>=2.31.0
python-dotenv>=1.0.0
matplotlib>=3.8.0
fpdf2>=2.7.0
streamlit-lottie
streamlit-authenticator==0.3.3
```

## Funcionalidades

### Dashboard municipal

A aplicação principal permite:

- Navegação entre municípios.
- Busca por nome no painel lateral.
- Seleção de indicadores censitários.
- Visualização da evolução histórica.
- Comparação entre dados observados e projeções.
- Exportação das informações em CSV.
- Aplicação de temas claros ou escuros.
- Cache de dados para melhorar o tempo de carregamento.

### Modelagem estatística

Os notebooks e scripts incluem experimentação com:

- Regressão Linear.
- Regressão Polinomial.
- Regressão Logística.
- Redes Neurais MLP.
- Máquinas de Vetores de Suporte.
- ARIMA.
- Ensemble de redes neurais.
- Curvas populacionais e cenários alternativos.

### Processamento dos dados

O pipeline realiza:

1. Carregamento dos CSV municipais.
2. Tratamento de separadores e codificações.
3. Conversão de números brasileiros.
4. Classificação automática dos indicadores.
5. Agrupamento por disponibilidade censitária.
6. Normalização para treinamento.
7. Geração de gráficos e projeções.
8. Exportação em CSV e Parquet.
9. Publicação de datasets derivados no repositório.

## Estrutura do projeto

```text
tcc/
├── .devcontainer/
│   └── devcontainer.json
├── data/
│   ├── indicadores_<municipio>_tratados.csv
│   ├── indicadores_<municipio>_tratados.parquet
│   ├── projecoes_<municipio>_2030_2040.csv
│   └── projecoes_<municipio>_2030_2040.parquet
├── Database./
├── Notebooks/
│   ├── Projeção_Censo_Belém.ipynb
│   ├── Projeção_Censo_Parauapebas.ipynb
│   ├── Projeção_Censo_Santarém.ipynb
│   ├── tcc_coringa - refatorado.py
│   ├── tcc_coringa_v2.py
│   └── modelo_prototipado
├── Streamlit/
│   ├── app.py
│   ├── assets/
│   └── config.toml
├── txt/
├── app.py
├── Arquivo_tcc.ipynb
└── requirements.txt
```

## Dados

A pasta `data` contém conjuntos organizados por município.

Cada município possui:

- Uma base de indicadores tratados.
- Uma versão em CSV.
- Uma versão em Parquet.
- Arquivos de projeções referentes a 2030 e 2040.

Os indicadores são derivados de bases censitárias e organizados por ano. O projeto contém dados para diversos municípios do estado do Pará, incluindo Belém, Santarém, Parauapebas, Abaetetuba, Castanhal e Marabá.

## Interface Streamlit

O arquivo principal da interface avançada está em:

- [`Streamlit/app.py`](https://github.com/LuanLindolfo/tcc/blob/main/Streamlit/app.py)
- [`Streamlit/config.toml`](https://github.com/LuanLindolfo/tcc/blob/main/Streamlit/config.toml)

A interface utiliza:

- Tema escuro personalizado.
- Paleta com azul, roxo e neon.
- Componentes de Plotly Express e Graph Objects.
- Sidebar responsiva.
- Navegação por município.
- Cache com `@st.cache_data`.
- Métricas e tabelas interativas.
- Identidade visual própria denominada “Scholaris”.

Existe também um [`app.py`](https://github.com/LuanLindolfo/tcc/blob/main/app.py) simplificado na raiz do projeto, responsável por demonstrar a geração de um hash temporário utilizando Streamlit.

## Ambiente de desenvolvimento

O repositório inclui configuração de Dev Container em:

- [`.devcontainer/devcontainer.json`](https://github.com/LuanLindolfo/tcc/blob/main/.devcontainer/devcontainer.json)

O ambiente utiliza:

- Imagem Python 3.11 baseada em Debian Bookworm.
- VS Code com extensões Python e Pylance.
- Instalação automática das dependências.
- Servidor Streamlit iniciado na porta `8501`.
- Preview automático da aplicação.

## Como executar localmente

### 1. Clone o repositório

```bash
git clone https://github.com/LuanLindolfo/tcc.git
cd tcc
```

### 2. Crie um ambiente virtual

```bash
python -m venv .venv
```

Ative o ambiente:

```bash
source .venv/bin/activate
```

No Windows:

```powershell
.venv\Scripts\activate
```

### 3. Instale as dependências

```bash
pip install -r requirements.txt
```

### 4. Execute a aplicação

```bash
streamlit run app.py
```

A aplicação pode ser acessada em:

```text
http://localhost:8501
```

Para executar a versão avançada:

```bash
streamlit run Streamlit/app.py
```

## Executando com Dev Container

1. Instale Docker e VS Code.
2. Instale a extensão **Dev Containers**.
3. Abra o repositório no VS Code.
4. Selecione **Dev Containers: Reopen in Container**.

A configuração instalará as dependências e iniciará o Streamlit automaticamente.

## Fluxo metodológico

```text
Bases censitárias
       ↓
Leitura e padronização
       ↓
Limpeza e conversão numérica
       ↓
Tratamento de indicadores
       ↓
Agrupamento por municípios
       ↓
Treinamento de modelos
       ↓
Avaliação e seleção
       ↓
Projeções para 2030 e 2040
       ↓
Visualização no Streamlit
       ↓
Exportação em CSV e Parquet
```

## Notebooks

O diretório `Notebooks` contém análises para municípios específicos:

- [`Projeção_Censo_Belém.ipynb`](https://github.com/LuanLindolfo/tcc/blob/main/Notebooks/Projeção_Censo_Belém.ipynb)
- [`Projeção_Censo_Parauapebas.ipynb`](https://github.com/LuanLindolfo/tcc/blob/main/Notebooks/Projeção_Censo_Parauapebas.ipynb)
- [`Projeção_Censo_Santarém.ipynb`](https://github.com/LuanLindolfo/tcc/blob/main/Notebooks/Projeção_Censo_Santarém.ipynb)

O notebook principal também está disponível diretamente na raiz:

- [`Arquivo_tcc.ipynb`](https://github.com/LuanLindolfo/tcc/blob/main/Arquivo_tcc.ipynb)

## Arquitetura atual

```text
┌────────────────────┐
│ Dados censitários  │
└─────────┬──────────┘
          │
          ▼
┌────────────────────┐
│ CSV / Parquet      │
└─────────┬──────────┘
          │
          ▼
┌────────────────────┐
│ Pandas / NumPy     │
│ Limpeza e análise  │
└─────────┬──────────┘
          │
          ▼
┌────────────────────┐
│ scikit-learn       │
│ MLP, SVM, Regressão│
└─────────┬──────────┘
          │
          ▼
┌────────────────────┐
│ Streamlit + Plotly │
│ Dashboard municipal│
└────────────────────┘
```

## Limitações atuais

- Não há descrição oficial nem licença declarada no repositório.
- Não existe arquivo `.env.example` para documentar configurações externas.
- Parte da geração de dados depende de caminhos locais ou Google Drive.
- Existem diferentes versões de scripts e notebooks com soluções similares.
- Os nomes dos arquivos e municípios devem ser preservados exatamente para evitar falhas de localização.
- O repositório não possui testes automatizados nem pipeline de CI/CD.
- Alguns scripts incluem publicação direta no GitHub, exigindo credenciais e atenção com segurança.

## Melhorias recomendadas

- Criar uma estrutura de pacotes em `src/`.
- Separar ingestão, tratamento, modelagem e apresentação.
- Consolidar os notebooks duplicados.
- Criar testes unitários para transformações e modelos.
- Adicionar configuração central com `pyproject.toml`.
- Implementar workflow de CI no GitHub Actions.
- Documentar fontes, data dictionary e período dos dados.
- Adicionar uma licença compatível com o uso acadêmico.
- Remover credenciais e tokens existentes em scripts históricos.
- Criar modelos versionados com métricas e metadados.
- Automatizar deploy da aplicação no Streamlit Community Cloud.

## Contribuição

Contribuições podem incluir:

- Correção de inconsistências nos dados.
- Inclusão de novos municípios.
- Testes de modelos adicionais.
- Melhorias de visualização.
- Organização dos notebooks.
- Documentação metodológica.
- Otimização do carregamento de dados.

Antes de enviar uma alteração, execute a aplicação localmente e valide:

- Caminhos dos arquivos.
- Nome dos municípios.
- Arquivos CSV ou Parquet disponíveis.
- Compatibilidade das dependências.
- Comportamento dos gráficos e projeções.

## Autor

**Luan Lindolfo**

- GitHub: [@LuanLindolfo](https://github.com/LuanLindolfo)
- Repositório: [tcc](https://github.com/LuanLindolfo/tcc)
