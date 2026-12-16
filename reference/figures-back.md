14/12/25, 17:57 Back - Revisión de mensajes


[Kwido](https://3.basecamp.com/5007776/projects/24200315) [› DESARROLLO › DDB-187](https://3.basecamp.com/5007776/buckets/24200315/todosets/8721882125) [- Fase Cambios](https://3.basecamp.com/5007776/buckets/24200315/todolists/9201974087) interfaz etxeT... [› Backlog](https://3.basecamp.com/5007776/buckets/24200315/todolists/9201974136)

# Back - Revisión de mensajes



Assigned to


Due on



[Jacobo C.](https://3.basecamp.com/5007776/buckets/24200315/todos/9341106940/edit?assign=true&replace=true) [Unai](https://3.basecamp.com/5007776/buckets/24200315/todos/9341106940/edit?assign=true&replace=true)


[Fri, Dec](https://3.basecamp.com/5007776/buckets/24200315/todos/9341106940/edit?replace=true&schedule=true) 19



Notes Con sobre 20 mensajes pendientes de leer,
entras, par de segundos ya tarda, debieramos revisar rendimiento.
¿falta de carga paginada? ¿igual la petición es muy bruta y podemos
reducirla?


El cliente reportaba que...


Mensajes. Me tarda bastante en cargar. En este caso hay 15, creo
recordar que llegasteis a implementar el separador de páginas (1-10,
10-20…), pero desde luego en esta versión no lo veo.


... pero yo creo que confunde, cenvir, que sí tiene paginación previous
next, con tablet, pensandoq ue debiera ver botones < >, siendo en tablet
mas recomendable el scroll, siempre que esté bien gestionado y vaya
fluido.


image.png


https://3.basecamp.com/5007776/buckets/24200315/todos/9341106940 1/3


14/12/25, 17:57 Back - Revisión de mensajes


Added by David O. on December 2


[Comments](https://3.basecamp.com/5007776/buckets/24200315/todos/9341106940) 1 reference [to](https://3.basecamp.com/5007776/buckets/24200315/todos/9341106940) this to-do


Dec 4

Beatriz Barber, Mobile developer

En la legacy he revisado y no se está usando carga paginada. De hecho, en la legacy
es incluso más lento: con el user '2 2 2' la petición ha tardado 10.48s, en la flutter
4.65s y desde postman 4.40s.


Dec 4

David Ortiz

Seguro que sí, pero que algo sea todavía peor no exime de ser cierto la lentitud que
estamos comentando.


Dec 4

Beatriz Barber, Mobile developer

El problema es que desde postman ya está tardando bastante. Habría que revisar de
back a ver si se puede optimizar Juanfran
Dejo una captura que me ha pasado Jacobo tras hacer una llamada al endpoint
/api/personas/3241/conversaciones


image.png


Wednesday Dec 10

David Espinosa

Pendiente implementar paginación también en App, actualmente está disponible en
API y no la estamos usando.


https://3.basecamp.com/5007776/buckets/24200315/todos/9341106940 2/3


14/12/25, 17:57 Back - Revisión de mensajes


Wednesday Dec 10

David Ortiz

[JCA: bug identificado, está cargando más conversaciones de las que debía y no está
funcionando el paginado. Vamos a limitar las conversaciones de momento y revisar
ese paginado.]


Espero que no acabemos con un limit de X, si no que la semana que viene p.ej
tengamos esto paginado.

Juanfran ¿esto no te aprueban entre las tareas par air haciendo?


Thursday Dec 11

David Ortiz

Descubro que ya tenemos un limit, que puede estar causando otro [problema. Se](https://3.basecamp.com/5007776/buckets/24200315/todos/9369917475)
debiera eliminar esa limitación, que no se si lleva ¿meses? metida como ñapa, tener
paginación real, y que la app la consuma.


En mi idea, si podemos hacer release prd etxetic, Unai fixearía y dejaríamos bien.


Thursday Dec 11

Jacobo Cardama, Project Manager

a revisar con Unai el rendimiento de estas consultas para tratar de reducir la carga
es posible que el límite de 20 se esté aplicando tarde en la lógica de la base de datos


Thursday Dec 11

Jacobo Cardama, Project Manager

le he dedicado una horita a esto, y mi conclusión es que hay que refactorizar el
cómo se obtienen las conversaciones, porque se lanzan muchas queries y
subqueries, obteniendo demasiada información en el proceso


Friday Dec 12

Unai, COO | Cofounder

(para mi memoria comentado con Jacobo: mensajes para app, considero que hay que
cambiar a que el api devuelva conversación y último mensaje (por mantener misma
vista / info), y que la app, cuando acceda a una conversación solicite el resto de
mensajes en ese momento, porque ahora mismo, carga las X conversaciones con
TODO su historial, cualquier otra cosa, son mini parches
quizás algún índice mejore la cosa, pero hay que ir recortando de entrada por esa
parte)


https://3.basecamp.com/5007776/buckets/24200315/todos/9341106940 3/3


