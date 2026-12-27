# contexto.md, qml-preflight

Última actualización: 24 dic 2026 (hora del centro de México).

## Qué es
Herramienta de línea de comandos y de Python de Jalil Muñoz. Revisa un circuito cuántico con parámetros antes de pagar hardware: tamaño del gradiente, si una computadora normal lo simula, mediciones necesarias y costo en Amazon Braket.

## Cómo funciona
Caminata aleatoria sobre cadenas de Pauli. Con ángulos independientes y simétricos los caminos no interfieren en promedio, así que el promedio del gradiente al cuadrado sale sin simular el estado. El certificado de error de corte es de arXiv 2409.01706.

## Resultado principal
35 de 36 casos dentro de dos errores estándar contra vector de estado. Con las mediciones recomendadas, circuitos de 10 qubits logran entre 96% y 100% del avance sin ruido de medición. Con diez veces menos, entre 63% y 94%.

## Probado
- Cuatro rutas independientes coinciden en circuitos al azar con todas las compuertas admitidas.
- Fermiones libres: la cuenta de cadenas da exactamente n(2n-1).
- 9 familias de circuitos de 4 a 100 qubits.

## No probado
- Hardware cuántico real: nunca. Los precios salen de la página de Braket al 21 dic 2026.
- 100 qubits con 100 capas de la familia "hardware efficient" (20,100 parámetros, tardaría horas).
- La PC de Jalil. La imagen de Docker solo se prueba en GitHub Actions.

## Decisiones
- Lo que sesgaría la estimación se rechaza con explicación: parámetros compartidos, ángulos fijos que no son múltiplos de pi/2, compuerta T.
- Razón señal a ruido de 0.3 por componente, elegida con 8 qubits y validada con 10.
- "candidate" no significa difícil de simular: solo que fallaron los simuladores que se prueban aquí.

## Reglas
- Costo cero. Sin afirmar ventaja cuántica. Solo cifras de corridas reales.
- Comentarios del código sin guiones. Commits solo como JalilSynth.

## Fuentes
- https://arxiv.org/abs/2409.01706
- https://arxiv.org/abs/2312.09121
- https://arxiv.org/abs/2611.18378
- https://aws.amazon.com/braket/pricing/
