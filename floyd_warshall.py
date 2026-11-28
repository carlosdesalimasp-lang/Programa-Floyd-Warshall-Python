# -*- coding: utf-8 -*-
"""
Programa interativo — Algoritmo de Floyd–Warshall
==================================================

Objetivo: encontrar o caminho de menor custo entre TODOS os pares de vértices
de um grafo ponderado (com arestas positivas, negativas, mas sem ciclos
negativos).

Entrada mínima solicitada ao usuário:
  1. Número de vértices (n).
  2. Lista de arestas no formato: origem destino peso.
     (Opcional: grafo direcionado ou não-direcionado.)

Saída mostrada:
  - Condição inicial: matriz de distâncias D^(0) (arestas diretas; ∞ onde não
    há conexão direta; 0 na diagonal).
  - (Opcional) Matriz de cada iteração k, que mostra a evolução do algoritmo.
  - Condição final: matriz D^(n) com a distância mínima entre cada par.
  - Consulta interativa de caminhos mínimos entre dois vértices quaisquer.

Complexidade: O(n^3) no tempo e O(n^2) na memória.
"""

# Símbolo usado para "infinito" (inexistência de caminho direto)
INF = float("inf")


# Levantada quando a entrada acaba (Ctrl+D ou fim do fluxo redirecionado),
# para o programa encerrar de forma elegante em vez de travar em loop.
class FimDaEntrada(Exception):
    pass


def _input(mensagem=""):
    """input() que vira FimDaEntrada quando não há mais dados disponíveis."""
    try:
        return input(mensagem)
    except EOFError:
        print()
        raise FimDaEntrada


# ---------------------------------------------------------------------------
# Funções de leitura e validação da entrada
# ---------------------------------------------------------------------------

def ler_inteiro(mensagem, minimo=None, maximo=None, padrao=None):
    """Lê um inteiro digitado pelo usuário, repetindo até ser válido."""
    while True:
        entrada = _input(mensagem).strip()
        if entrada == "" and padrao is not None:
            return padrao
        try:
            valor = int(entrada)
        except ValueError:
            print("  ! Digite um número inteiro.")
            continue
        if minimo is not None and valor < minimo:
            print(f"  ! O valor deve ser maior ou igual a {minimo}.")
            continue
        if maximo is not None and valor > maximo:
            print(f"  ! O valor deve ser menor ou igual a {maximo}.")
            continue
        return valor


def ler_sim_nao(mensagem, padrao=True):
    """Lê resposta S/N. Retorna True (S) ou False (N)."""
    sufixo = " [S/n] " if padrao else " [s/N] "
    while True:
        entrada = _input(mensagem + sufixo).strip().lower()
        if entrada == "":
            return padrao
        if entrada in ("s", "sim", "y", "yes"):
            return True
        if entrada in ("n", "nao", "não", "no"):
            return False
        print("  ! Responda S (sim) ou N (não).")


def eh_numero(texto):
    try:
        float(texto)
        return True
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# Construção das matrizes inicial (distâncias e predecessores)
# ---------------------------------------------------------------------------

def construir_matrizes(n, arestas):
    """
    Cria a matriz de distâncias inicial D^(0) e a matriz de predecessores P.

    D[i][j] = peso da aresta direta i -> j; INF se não existir; 0 na diagonal.
    P[i][j] = vértice anterior a j no melhor caminho conhecido até i -> j
              (usado para reconstruir o caminho); None se não há caminho.
    """
    D = [[INF] * n for _ in range(n)]
    P = [[None] * n for _ in range(n)]

    for i in range(n):
        D[i][i] = 0
        P[i][i] = i

    for u, v, w in arestas:
        i, j = u - 1, v - 1  # conversão: usuário usa 1..n; código usa 0..n-1
        # Se houver arestas duplicadas, fica com a de menor peso
        if w < D[i][j]:
            D[i][j] = w
            P[i][j] = i

    return D, P


# ---------------------------------------------------------------------------
# Exibição formatada de matrizes
# ---------------------------------------------------------------------------

def formatar_valor(v):
    if v == INF:
        return "∞"
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(round(v, 4))


def exibir_matriz(matriz, titulo, n):
    """Imprime uma matriz de distâncias com os vértices rotulados de 1 a n."""
    rotulos = [str(i + 1) for i in range(n)]
    larguras = []
    for j in range(n):
        w = max(len(formatar_valor(matriz[i][j])) for i in range(n))
        larguras.append(max(w, len(rotulos[j])))

    print(f"\n--- {titulo} ---")
    cabecalho = "        " + "".join(
        f"{rotulos[j]:>{larguras[j] + 2}}" for j in range(n)
    )
    print(cabecalho)
    for i in range(n):
        linha = f"  {rotulos[i]:>3}  " + "".join(
            f"{formatar_valor(matriz[i][j]):>{larguras[j] + 2}}"
            for j in range(n)
        )
        print(linha)
    print("  (∞ = não há caminho; diagonal = 0, distância do vértice até ele mesmo)")


# ---------------------------------------------------------------------------
# Núcleo: algoritmo de Floyd–Warshall
# ---------------------------------------------------------------------------

def floyd_warshall(D_inicial, P_inicial, mostrar_iteracoes=True):
    """
    Executa Floyd–Warshall.

    Para cada vértice intermediário k (de 0 a n-1), atualiza:
        D[i][j] = min(D[i][j], D[i][k] + D[k][j])

    Retorna as matrizes finais de distâncias (D) e predecessores (P).
    """
    n = len(D_inicial)
    # Trabalha em cópias para não alterar a condição inicial exibida
    D = [linha[:] for linha in D_inicial]
    P = [linha[:] for linha in P_inicial]

    for k in range(n):
        for i in range(n):
            for j in range(n):
                if D[i][k] != INF and D[k][j] != INF:
                    candidato = D[i][k] + D[k][j]
                    if candidato < D[i][j]:
                        D[i][j] = candidato
                        P[i][j] = P[k][j]
        if mostrar_iteracoes:
            exibir_matriz(D, f"Iteração k = {k + 1} (vértice {k + 1} como intermediário)", n)

    return D, P


def tem_ciclo_negativo(D):
    """Floyd–Warshall indica ciclo negativo quando D[i][i] < 0."""
    n = len(D)
    ciclos = []
    for i in range(n):
        if D[i][i] < -1e-9:
            ciclos.append(i + 1)
    return ciclos


def reconstruir_caminho(P, origem, destino):
    """
    Usa a matriz de predecessores para montar a sequência de vértices
    do caminho mínimo origem -> destino.

    Retorna:
      - lista de vértices (1..n) se houver caminho;
      - None se não houver conexão;
      - "ciclo" se a cadeia de predecessores fechar (ciclo negativo:
        o caminho mínimo não é bem definido).
    """
    i, j = origem - 1, destino - 1
    if P[i][j] is None:
        return None
    sequencia = [j]
    visitados = {j}
    while sequencia[-1] != i:
        anterior = P[i][sequencia[-1]]
        if anterior is None or anterior in visitados:
            return "ciclo"
        visitados.add(anterior)
        sequencia.append(anterior)
    sequencia.reverse()
    return [v + 1 for v in sequencia]


# ---------------------------------------------------------------------------
# Entrada interativa do grafo
# ---------------------------------------------------------------------------

def coletar_grafo_exemplo():
    """
    Grafo exemplo didático (dirigido, acíclico, com uma aresta negativa).
    Não há ciclo negativo, portanto todas as distâncias finais são bem definidas.
    Resultado esperado da matriz final D^(4):
        1:  0   2   5   3
        2:  ∞   0   3   1
        3:  ∞   ∞   0  -2
        4:  ∞   ∞   ∞   0
    """
    n = 4
    direcionado = True
    arestas = [
        (1, 2, 2),
        (1, 3, 6),
        (1, 4, 8),
        (2, 3, 3),
        (2, 4, 5),
        (3, 4, -2),
    ]
    return n, direcionado, arestas


def coletar_grafo_usuario():
    print("\n=== Entrada dos dados do grafo ===")
    n = ler_inteiro("Número de vértices: ", minimo=1, maximo=50)
    direcionado = ler_sim_nao("O grafo é direcionado? (não = não-direcionado, arestas nos dois sentidos)")

    m = ler_inteiro(f"Quantas arestas? (0 = nenhuma aresta): ", minimo=0)
    arestas = []
    print("\nDigite cada aresta como: origem destino peso")
    print(f"(vértices de 1 a {n}; peso pode ser negativo ou decimal, ex.: 1 2 -3.5)\n")
    for idx in range(1, m + 1):
        while True:
            try:
                entrada = _input(f"Aresta {idx}: ").strip()
            except FimDaEntrada:
                return n, direcionado, arestas
            partes = entrada.split()
            if len(partes) != 3:
                print("  ! Formato inválido. Use: origem destino peso (ex.: 1 2 3)")
                continue
            if not all(eh_numero(p) for p in partes):
                print("  ! Origem, destino e peso devem ser numéricos.")
                continue
            u, v, w = int(float(partes[0])), int(float(partes[1])), float(partes[2])
            if not (1 <= u <= n and 1 <= v <= n):
                print(f"  ! Origem e destino devem estar entre 1 e {n}.")
                continue
            break
        arestas.append((u, v, w))
        if not direcionado:
            # Grafo não-direcionado: a aresta existe nos dois sentidos
            arestas.append((v, u, w))

    return n, direcionado, arestas


# ---------------------------------------------------------------------------
# Consulta interativa de caminhos após o resultado
# ---------------------------------------------------------------------------

def consultar_caminhos(D, P, n, ciclos=None):
    print("\n=== Consulta de caminhos mínimos ===")
    print("Digite origem e destino (ex.: 1 3) para ver a distância e o caminho.")
    print("Deixe vazio ou digite 'sair' para voltar ao menu.\n")
    ciclos = ciclos or []
    while True:
        try:
            entrada = _input("Consulta (origem destino): ").strip()
        except FimDaEntrada:
            break
        if entrada == "" or entrada.lower() in ("sair", "s", "q", "quit"):
            break
        partes = entrada.split()
        if len(partes) != 2 or not all(eh_numero(p) for p in partes):
            print("  ! Use: origem destino (ex.: 1 3).")
            continue
        origem, destino = int(float(partes[0])), int(float(partes[1]))
        if not (1 <= origem <= n and 1 <= destino <= n):
            print(f"  ! Vértices devem estar entre 1 e {n}.")
            continue

        i, j = origem - 1, destino - 1
        if D[i][j] == INF:
            print(f"  Não existe caminho de {origem} até {destino}.")
        else:
            caminho = reconstruir_caminho(P, origem, destino)
            custo = formatar_valor(D[i][j])
            if caminho == "ciclo":
                print(f"  Distância indicada: {custo}")
                print(f"  ! Existe um ciclo negativo entre {origem} e {destino}: o caminho")
                print(f"    mínimo não é finito (o custo pode diminuir indefinidamente).")
            else:
                print(f"  Distância mínima de {origem} até {destino}: {custo}")
                print(f"  Caminho: {' → '.join(str(v) for v in caminho)}")
                if ciclos:
                    print("  ! Atenção: este grafo possui ciclo negativo; os valores")
                    print("    exibidos não representam um mínimo finito (o custo pode")
                    print("    diminuir indefinidamente ao repetir o ciclo).")


# ---------------------------------------------------------------------------
# Fluxo principal
# ---------------------------------------------------------------------------

def executar_para_grafo(n, direcionado, arestas):
    tipo = "direcionado" if direcionado else "não-direcionado"
    print(f"\nGrafo {tipo} com {n} vértices e {len(arestas)} ligações.")
    if arestas:
        print("Arestas fornecidas:")
        for u, v, w in arestas:
            print(f"  {u} → {v} (peso {formatar_valor(w)})")

    # 1) Condição inicial: matriz D^(0)
    D0, P0 = construir_matrizes(n, arestas)
    exibir_matriz(D0, "CONDIÇÃO INICIAL — Matriz D^(0) (arestas diretas)", n)

    # 2) Executa o algoritmo (com ou sem exibir as iterações intermediárias)
    mostrar = ler_sim_nao("\nDeseja ver as matrizes de cada iteração k do algoritmo?")
    Df, Pf = floyd_warshall(D0, P0, mostrar_iteracoes=mostrar)

    # 3) Condição final: matriz D^(n)
    exibir_matriz(Df, "CONDIÇÃO FINAL — Matriz D^(n) (distâncias mínimas após Floyd–Warshall)", n)

    # 4) Verifica ciclos negativos
    ciclos = tem_ciclo_negativo(Df)
    if ciclos:
        print("\n  ! Atenção: ciclo negativo envolvendo o(s) vértice(s): "
              + ", ".join(map(str, ciclos)))
        print("    Nesse caso os valores não são bem definidos (é possível diminuir")
        print("    o custo indefinidamente ao repetir o ciclo).")

    # 5) Permite consultar caminhos específicos
    consultar_caminhos(Df, Pf, n, ciclos)


def menu():
    print("=" * 70)
    print("        ALGORITMO DE FLOYD–WARSHALL — TODOS OS PARES DE CAMINHO MÍNIMO")
    print("=" * 70)
    while True:
        print("\nMenu principal:")
        print("  1. Usar o grafo exemplo (pronto, para testar rapidamente)")
        print("  2. Informar um grafo novo (entrada interativa)")
        print("  3. Sair")
        opcao = ler_inteiro("Escolha uma opção (1/2/3): ", minimo=1, maximo=3)

        if opcao == 1:
            n, direcionado, arestas = coletar_grafo_exemplo()
            executar_para_grafo(n, direcionado, arestas)
        elif opcao == 2:
            n, direcionado, arestas = coletar_grafo_usuario()
            executar_para_grafo(n, direcionado, arestas)
        else:
            print("\nEncerrando. Até a próxima!")
            break


if __name__ == "__main__":
    try:
        menu()
    except FimDaEntrada:
        print("\nEncerrando. Até a próxima!")
