# APUNTES SOBRE LA BASE DE DATOS DEL PROYECTO

DESDE LA EXPERIENCIA DE BADOK


En la práctica diaria se han detectado algunos problemas con la base de
datos de Badok, problemas de distinta índole que necesitarán soluciones
propias. Algunas de esas cuestiones se apuntaban en el pliego de
prescripciones técnicas en el punto 4.3 refererido al CMS, al describir las
particularidades de los elementos claves de la base de datos: artistas,
discos y canciones.


- **Estructura relacionada y subordinada**

En la actual estructura de datos existe una jerarquía: 1. Taldea 2. Diskoa 3.
Abestia.

 - Al añadir un nuevo disco es obligatorio adjudicarlo con un grupo o
artista. En caso de que el grupo no esté en la base de datos, primero hay
que añadir el nuevo grupo y luego añadir el nuevo disco.

 - De igual manera, al añadir una nueva canción es obligatorio adjudicarla
a un disco. En caso de que el disco no esté en la base de datos, primero
hay que añadir el nuevo disco y luego añadir la nueva canción.

Este planteamiento jerárquico es lógico y correcto. En el nuevo sistema
tiene su importancia porque se pretende que la música la suban los
propios grupos dueños de los derechos correspondientes (o sus
representantes autorizados). Por tanto, para subir una canción es
imprescindible estar registrado previamente como grupo o artista, y por
tanto un nuevo disco o una nueva canción se crea desde el grupo ya
dado de alta.

Se plantean varias cuestiones:

1. ¿Cómo crear discos y canciones de una manera fácil e intuitiva?
1.1 ¿Qué opciones tiene el grupo registrado y qué pasos debe seguir?

 - ¿Añadir disco?

 - ¿Añadir canción? (Para añadir una cancion a un disco ya creado?)
1.2 ¿Cómo lo hace el administrador?

2. ¿Cómo subir fácilmente una canción avance musical de un disco?
¿Sería posible subir una canción avance directamente como single (sin


que tener que crear previamente un nuevo disco)?

3. ¿Qué elementos se deberán poder subir desde el grupo?
Actualmente, en la ficha del grupo se pueden añadir: discos, vídeos,
hemeroteca y archivos. ¿Se podrían añadir otros elementos, como
próximos conciertos…?


- **Identificadores únicos**

¿Deberíamos crear identificadores únicos para grupos, discos y
canciones?

Uno de los problemas habituales de BADOK es la coincidencia de
nombres de discos y canciones (además de las versiones de una misma
canción), que lleva a tener que modificar el slug para poder crear URLs
únicas. ¿No sería mejor utilizar IDs únicos para desambiguar?


- **Visualización de los tres elementos relacionados** (taldea-diskoa-abestia)

Debido a la repetición de nombres de discos y canciones se cree
conveniente que el sistema visualice conjuntamente los tres parámetros
(artista-disco-canción) para que en la identificación no haya dudas. En el
uso actual de la base datos en determinados usos (como añadir una
canción a una lista o añadir una novedad) al buscar/seleccionar una
cancion sólo se visualizan dos parámetros y en determinados casos se
crea confusión al coincidir nombres iguales. Siendo necesarios los tres
elementos a la vez para desambiguar.


FITXA DE GRUPO


La ficha de grupo actual recoge los siguientes campos:







|TALDEA|Col2|Col3|Col4|
|---|---|---|---|
||Izena|||
||Deskribapena|Gehitu editorea||
|||Testua||
||Biografía|Gehitu editorea||
|||Testua||
||Jaiotza|||
||Amaiera|||
||URL|||
||Publikatu|(check)||
||Irudia|Argazkia igo/<br>aukeratu||
||Bakarlaria|(check)||
||Herria|||
||Slug|||
||Partaideak|Gehitu media||
|||Testu editorea||
||Diskoetxea<br>(orain)|||
||Talde lagunak|||
||Generoak|||
||Diskoetxe<br>historiala|||
||[Gorde]|||


En principio, todos los campos/elementos se dan por válidos para la nueva
base de datos.


¿Hay que añadir algo?

Se plantean tres ideas:

## - Género (añadir un campo que marque internamente el género del grupo/

artista: emakumezkoa/gizonezkoa/bestelakoa)
Es evidente que no es una cuestión fácil y que tenemos que estudiar si
es viable, es decir, si hay un claramente un criterio razonable para hacer
esta clasificación.
En el caso de los artistas definidos como solistas no es tan problemático
como en el caso de los grupos.
## - Grupos semejantes / cercanos

Sería una información que podria servir para crear recomendaciones
(radios/listas) personalizadas.
En el campo “Talde Lagunak” se incluyen grupos relacionados muy
directamente (grupos anteriores de una artista, grupos con los que ha
colaborado un artista). Los grupos semejantes / cercanos serían
musicalmente parecidos y vitalmente cercanos.
## - Etiquetar los miembros de los grupos (“partaideak”)

Actualmente, en la ficha de un grupo hay un campo (que es un editor de
texto) para incluir los miembros del grupo. ¿Sería interesante crear una
base de datos con los miembros de los grupos, es decir, con los
intérpretes (musikariak)? ¿En ese caso sería necesario crear y relacionar
otra base de datos con los instrumentos, tenidendo en cuenta que cada
músico puede interpretar distintos instrumentos?


FICHA DE DISCO


La ficha de grupo actual recoge los siguientes campos:
















|DISKOA|Col2|Col3|Col4|
|---|---|---|---|
||Nabarmen|(chekc)|(azalean agertu<br>edo ez)|
||Izena|||
||Deskribapena|||
||Irudia|Argazkia igo/<br>aukeratu||
||Pdf|||
||Formatoa|(desplegablea)|SG<br>LP<br>DVD<br>Liburua<br>EP<br>CD<br>CD-DVD<br>VHS<br>K<br>Askoren artean<br>CD-LP<br>DG (digitala)<br>CD-Liburua|
||Bilduma|(Nombre de la<br>colección)||
||Urtea|||
||Iraupena|||
||Argi kodea|?||
||Moldaketak|||
||Azala|(egilea?)||
||Taldekideak|Gehitu media||
|||Testu editorea||
||Estudioa|||
||Teknikaria|||
||Beste|Gehitu media||
|||Testu editorea||
||Kolaboratzaileak|Gehitu media||


|Col1|Col2|Testu editorea|Col4|
|---|---|---|---|
||Beste teknikariak|Gehitu media||
|||Testu editorea||
||Erosi url Gor|||
||Erosi url Hotsak|||
||Erosi url<br>Bidehuts|||
||Erosi url<br>Bonberenea|||
||Erosi url Elkar|||
||Erosi url<br>Bandcamp|||
||Erosi url iTunes|||
||Erosi url Amazon|||
||Erosi url Baga<br>Biga|||
||Erosi url<br>artistaren gunea|||
||Slug|||
||Taldea|||
||Diskoetxea|||
||Generoak|||
||[Gorde]|||


En el caso de la ficha del disco se han detectado dos problemas:


1. URL de compra
En la nueva plafatorma parece que el campo de la URL de compra no va
a tener sentido.
En todo caso se podria dejar un campo para “tienda digital” por si algún
grupo tuviese interés.


2. Formato
En este campo hay un desplegable con 13 opciones. Posiblemente este
campo en su momento se pensó desde el punto de vista catalogador,


en el que se registra a nivel informativo los distintos formatos en los que
se publica un disco.
Desde el punto de vista de la plataforma, nos interesan especialmente
los formatos digitales. Las plataformas diferencian tres formatos:

  - Single

  - EP

  - Album
Tendríamos que revisar nuestra clasificación y ver cuál es la forma más
razonable de categorizar los discos..


¿Hay que añadir algo?


Creo que es importante añadir un campo o funcionalidad para programar
la publicación de los discos. La publicación va relacionada con la
promoción y es necesario ordenar y coordinadar los pasos a dar. Dará
libertad al administrador/editor y a los grupos para organizarse.

También habría que tener en cuenta la opción de despublicar un disco.


Además, como en el caso de los grupos se podrían añadir a nivel interno
algun metadato:

## - discos similares

Serviría para ajustar un poco más las recomendaciones o la creación
automatica de listas/radios.

## - miembros del grupo

En este caso también valdría tener etiquetas con los nombres de los
músicos que han participado en la grabación del disco.


FICHA DE CANCIÓN


La ficha de canción actual recoge los siguientes campos:








|ABESTIA|Col2|Col3|Col4|
|---|---|---|---|
||Izena|||
||Publikatu|(check)||
||Info|(Musika eta<br>hitzak: )||
||Spotify (url-a)|||
||Youtube|||
||Deezer|||
||Bandcamp|||
||Soundcloud|||
||Mp3|mp3 igo/<br>aukeratu||
||Hitzak|Gehitu media||
|||Testu editorea||
||Track number|||
||Erosi url Gor|||
||Erosi url Hotsak|||
||Erosi url<br>Bidehuts|||
||Erosi url<br>Bonberenea|||
||Erosi url Elkar|||
||Erosi url<br>Bandcamp|||
||Erosi url iTunes|||
||Erosi url Amazon|||
||Erosi url Baga<br>Biga|||
||Played Youtube|||
||Played Deezer|||


|Col1|Played<br>Bandcamp|Col3|Col4|
|---|---|---|---|
||Played<br>Soundcloud|||
||Played mp3|||
||Played total|||
||Slug|||
||Diskoa|||
||Gorde|||

## • En la ficha de las canciones hay una casilla para marcar si se quiere

publicar inmediatamente una canción o no. En vez de esta solución
habría habilitar la función de programar la publicación de una canción.
Añadiendo la opción de despublicar.

## • El campo de Info (información) se utiliza para detallar los autores de la

música y la letra, de forma conjunta. Sería más razonable tener esa
información de forma separada en dos campos, por una parte, autor o
autores de la música, y, por otro, autor o autores de la letra.

## • Fuentes externas del audio

Migraremos las URLs de las fuentes externas de audio, en su totalidad,
aunque de cara al usuario sólo implementemos Youtube (y quizá también
Bandcamp, para asegurar al principio el máximo de música escuchable).
Como hay una pequeña parte pero valiosa del catálogo general que sólo
está en Spotify, creo que habría que valorar la opción “Entzun Musika
Berritik kanpo” (Escucha fuera de Musika BERRIA) que con un enlace se
abriese la canción o el disco en Spotify. Las fuentes externas deberán
tener una colocación secundaria en la nueva ficha

## • Fuente propia de audio

En este campo, habrá que añadir información sobre los formatos de
audio que acepta la plataforma. Será un campo destacada.

## • URLs de compra

No parece que tenga mucho sentido en la nueva plataforma.


## • Played

Estos campos habrá que repensarlos. Seguramente estos datos en vez
de aparecer en la ficha de la canción aparecerán en otro lugar. Pero se
puede valorar si merece la pena que tambien aparezcan en la ficha de
cada canción.


¿Hay algo que añadir?


- Versiones
Tal vez sea interesante añadir una opcion para añadir otras versiones de la
misma canción.


- Género musical (?)
El género o estilo musical se aplica a artistas y discos. A veces un artista o
un disco lleva asociado más de un género musical. Tal vez se podría
adjudicar automáticamente a cada cancion los estilos musicales
asignados al disco correspondiente. Y luego poder afinar más en las
canciones, quitando y poniendo estilos.


FITXA DE VÍDEO


Los campos de la fitxa de vídeo son los siguientes:






|BIDEOA|Col2|Col3|Col4|
|---|---|---|---|
||Izena|||
||Tetua|Gehitu media||
|||Testu editorea||
||Youtube url|||
||Vimeo url|||
||Irudia|Argazkia igo/<br>aukeratu||
||Taldea|||
||Gorde|||



El uso actual común es utilizar un enlace de Youtube para dar acceso a los
vídeos.


Para la nueva plataforma, la previsión es seguir utilizando los vídeos de
Youtube pero habrá que añadir otra opción: subir el vídeo desde el archivo
multimedia de Berria (MAM).


Aquí también se ve recomendable la opción de programar la publicación
de un vídeo (y tambien la posibilidad de despublicarlo).


FITXA DE DISCOGRÁFICA


Los campos actuales de fitxa de discográfica son los siguientes:







|DISKOETXEAK|Col2|Col3|Col4|
|---|---|---|---|
||Izena|||
||Deskribapena|Gehitu media||
|||Testu editorea||
||Url|||
||Irudia|Argazkia igo/<br>aukeratu||
|||||
||Slug|||
||Publikatu|(check)||
||Talde historiala|||


Los campos son válidos y no se proponen cambios para la nueva
plataforma.


FITXA DE PLAYLIST DE AUTOR








|ZERRENDA|Col2|Col3|Col4|
|---|---|---|---|
||Izena|||
||Irudia|Argazkia igo/<br>aukeratu||
|||||
||Intro|Gehitu media||
|||Testu editorea||
||Deskribapena|Gehitu media||
|||Testu editorea||
||Egilearen izena|||
||Egilearen jaiotza|||
||Nabarmen|(check)||
||Slug|||
||Zerrendan|(artistak)||
||Generoak|||
||Gorde|||
|||||
|||||
|Lotutako edukiak|Zerrendako<br>abestiak|||



Las playlist actuales en BADOK son de autor. Por ello se incluye un campo
para el nombre del autor de la lista y otro para su fecha de nacimiento y
existen dos campos para presentar la lista (una entradilla y un texto).


Existe actualmente la opción de apilar canciones para escuchar a
continuación, creándose una especie de lista que aparece en el player.

En los dos casos, el gran problema es que al mezclar fuentes distintas de
audio la reproducción se interrumpe cuando la fuente del audio proviene
de Youtube o Spotify.


El resultado es una lista de reproducción frustada. Por ello para realizar la
lista de novedades del año impulsada por el Azoka de Durango se
construye exclusivamente con fuente propia (mp3).


¿Cómo abordar el tema de las listas en la nueva plataforma?

## • Listas de autor

No es una decision fácil, pero creo que debemos prescindir de las listas
de autor. Se puede considerar como una fórmula que se ha exprimido
bastante y que está algo ‘quemada’ (además de los problemas de
reproducción, se puede argumentar que es difícil encontrar nuevos
autores de listas).
Para el caso de las listas de fin de año que recogen lo mejor del año
propongo una alternativa: darles el tratamiento de artículos que llevan
incrustadas las canciones elegidas, una a una, y no en formato lista.

## • Lista de novedades del año (Durangoko Azoka) y similares

Actualmente, con el formato de listas de autor también se publican unas
listas especiales: novedades del año (Durangoko Azoka), Herri Urratsen
musika lehiaketa, festival EHZ… Para este tipo de listas, como se basan en
el catálogo propio, se propone utilizar el formato de listas de
recomendación.

## • Listas de recomendación (o radios/emisoras)

Este tipo de listas son fundamentales porque van a ser una herramienta
clave para ayudar a descubrir música y a facilitar la escucha de música
(con prouestas variadas y atractivas). Estas listas pueden ser de dos
tipos:

 - editoriales y creadas manualmente y con imaginación

 - o también semiautomáticas (creadas en base a metadatos y a una serie
de reglas).
Estas listas se crearán exclusivamente con las canciones de catálogo
propio, para garantizar la reproducción sin interrupciones.
Para crear estas listas su utilizará una herramienta de búsqueda que
combine los tres elementos principales de la base de datos: artista/
disco/canción. Asegurando que se visualizan los tres, para garantizar la
selección correcta de cada canción.
La estructura de estas listas debería contemplar los siguientes
elementos:

 - Imagen

  - Cintillo

  - Título

 - Autor: para identificar que ha sido creada por el equipo de Musika


Berria

 - Texto breve de presentación

 - Información sobre número de pistas y duración

## • Listas creadas por l@s usuari@s

Se pretende dar opción a l@s usuari@s a crear, guardar, modificar y
borrar listas con las canciones elegidas, añadiéndolas de forma fácil e
intuitiva. En este caso hay una duda importante: ¿limitar la creación de
listas al catálogo propio o abrirla a todo el catálogo?

  - si se opta por limitar las canciones de las listas al catálogo propio,
habría que añular la funcionalidad de crear lista/añadir a una lista en las
demás canciones.

 - si se opta por permitir añadir todo tipo de canciones, habría que
advertirle al usuario de alguna manera que la experiencia no va a ser
perfecta.


# ANÁLISIS DE LA BASE DE DATOS DEL PROYECTO (parte 2)

NOVEDADES


En el proyecto actual de Badok se crearon tres secciones complementarias para dar
un impulso a la oferta de novedades.


- Azken kantuak (últimas canciones)

Esta sección se utiliza actualmente para mostrar principalmente los avances
musicales (los singles de promoción de los discos). También puede utilizarse para
destacar una de las canciones de un nuevo disco. Existe un módulo en portada que
recoge las últimas diez canciones publicadas en Badok. Y todo se recoge en un
listado de últimas canciones.

¿Como funciona? Con una ficha que tiene los siguientes campos:

 - Título

 - Texto (para añadir información sobre la canción)

 - Imagen (portada del disco o similiar)

 - Un selector para seleccionar la cancion correspondiente

En el sistema actual, cada canción-novedad tiene una página propia (ejemplo:
[https://www.badok.eus/kantua/zirrara-2/), distinta a la página de la canción en sí](https://www.badok.eus/kantua/zirrara-2/)
[misma (https://www.badok.eus/euskal-musika/bakelite/zirrara). Se crea, por tanto,](https://www.badok.eus/euskal-musika/bakelite/zirrara)
una duplicidad que habría que evitar.

La página de la canción tiene un diseño complejo que no es muy práctico en el
móvil. La página de la canción novedad es más sencillo y más útil para ser
compartida y escuchada en el móvil.


- Azken diskoak (últimos discos)

Esta sección se utiliza actualmente para mostrar los discos nuevos, ordenados por
fecha de publicación. Existe un módulo en portada que recoge los últimos diez
discos publicados. Y todo se recoge en un listado de últimos discos.

Los campos son similares a los de las últimas canciones:

 - Título

 - Texto (para añadir información sobre el disco)


 - Imagen (portada del disco)

 - Un selector para seleccionar el disco correspondiente

En este caso no hay duplicidad. La página de cada disco es la misma.


- Azken bideoak (últimos vídeos)

Esta sección se utiliza para mostrar los últimos videoclips publicados.

Los campos son similares a los anteriores:

 - Título

 - Texto (para añadir información sobre el vídeo)

 - Imagen

 - Un selector para seleccionar el vídeo correspondiente

En este caso tenemos los vídeoclipss en dos sitios: en la página del grupo y en la
página del último vídeo.


¿Cómo abordar estas secciones en la nueva plataforma?

## • En el caso de las canciones-novedades lo lógico sería contar con una página/

pantalla por canción, y desde la ficha de cada canción tener la opción de
categorizarla como novedad para que aparezca en el bloque correspondiente de la
portada y en el listado de novedades.

## • ¿Debemos separar las canciones novedades y los discos nuevos o debemos

tratarlos como novedades de forma conjunta? Teniendo en cuenta el volumen de
producción musical, creo que sería adecuado tener un sólo apartado para
novedades de canciones y discos (bien identificados), y que luego tenga filtros
(single, EP, y álbum) para discriminar. Como se puede ver en Qobuz, en portada
tienen un bloque para novedades con 24 elementos y luego hay un botón para “ver
todos”. En este bloque sólo incluyen álbumes y EPs, por lo que no utilizan filtros
para diferenciar canciones y discos.

## • En el caso de los videoclips, al tratarse de vídeos de Youtube, habría que tratarlos

de forma separada. Debería de haber una sóla pantalla/página por vídeoclip, y con
la opción en su ficha de poder añadir al bloque correspondiente de portada.


PODCASTS


Actualmente contamos con un listado para un único podcast ( _Dunbala_ ), en el que se
visualizan todos los episodios publicados. La producción de este podcast se ha dado
por finalizada y ya no se actualiza. Para escuchar el podcast Dunbala en BADOK, se
conectó con el feed de iVoox (donde de suben los audios), y se iba añadiendo cada
episodio a un listado creado.


Cada episodio recababa los siguientes elementos desde el feed de iVoox:
## - Título - Descripción del episodio - iVoox GUID - iVoox MP3 - Abestia ID


Esta semana, el jueves, vamos a empezar a publicar otro podcast semanal ( _Murmur_ ),
con la vocación de seguir produciéndose también con la nueva plataforma. El
sistema de publicación ahora será como el de _Dunbala_ .


Los podcasts en la nueva plataforma


Se pretenden introducir diferentes cambios en la gestion de los podcasts en la nueva
plataforma:

## • Se contempla que coexistan más de un podcast. Por ejemplo, se plantea conservar

el archivo de los podcasts _Dunbala_ y _Murmur_, y seguir con la actualización de este
último. Y se mantiene abierta la posibilidad de añadir algún otro podcast de música
de producción externa.

## • Como el resto de podcasts de BERRIA, se pretende que los podcasts de Musika

Berria se emitan desde el streaming propio. En el caso de BERRIA los podcast se
alojarán en el nuevo MAM. En el caso de Musika Berria lo lógico es que también se
haga así y luego se conecten con el CMS de la plataforma.

## • Cada podcast tendrá su propia descripción e imagen, y el listado correspondiente

de episodios. Cada episodio tendrá su título, su descripción y su imagen (que
puede ser la genérica del podcast).


HISTORIA


El actual BADOK tiene una sección sobre la historia de la canción vasca moderna.
Consta de una página índice y de nueve capítulos. La estructura de los capítulos es
sencilla, consta de los siguientes campos:

## - Titular - Texto (con primer párrafo en negrita) - Una foto principal - Resumen (sirve para pintar en el índice el comienzo del primer párrafo del texto a

modo de entradilla).


La historia en la nueva plataforma


La idea es mantener los nueve capítulos de historia y añadir alguno nuevo para
actualizar la historia con las primeras décadas del siglo XXI.


En los capítulos actuales se prevee la posibilidad de añadir alguna imagen en el
desarrollo del texto o de forma paralela (para ilustrar mejor los protagonistas de cada
época) y la conveniencia de añadir al final del texto (o en algún otro lugar) una
muestra de algunas canciones representativas del tiempo del capítulo (una forma de
escuchar esas canciones sin salir de la página).


# ANÁLISIS DE LA BASE DE DATOS DEL PROYECTO (y parte 3)

REVISTA


En la actual base de datos hay una parte dedicada a la labor informativa, en la que se
publican noticias, crónicas, entrevistas, críticas o reseñas.


La estructura es casi la misma en todos los casos:
## - Título - Entradilla - Texto (donde se pueden insertar imágenes y vídeos) - Imagen principal


La única diferencia se da en el caso de las entrevistas, que existe un campo para el
nombre de la persona entrevistada.


Las entrevistas están diferenciadas por una etiqueta: “elkarrizketa”.


Las crónicas tambien llevan su etiqueta: “kronika”.


La revista en la nueva plataforma


Una parte importante de los contenidos informativos que se publican actualmente en
Badok provienen de Berria. Se publican previamente en Berria y luego se copian en
Badok. Generalmente, entrevistas y noticias. En el futuro se pretende añadir las
críticas o reseñas.


Teniendo en cuenta ese flujo de trabajo el objetivo es conectar el CMS de Berria
(Comitium) con el de la nueva plataforma, para que de ese modo la redacción de la
mayoría de contenidos se ejecute en el CMS de Berria. De esa manera los contenidos
creados entrarán en el flujo de trabajo de Berria que incluye revisión editorial y
corrección lingüística.


Por tanto, es necesario tener en cuenta la estructura de los distintos tipos de artículos
del CMS de Berria.


La tipología de artículos principal en Comitium es la siguiente:


   - Noticia

   - Reportaje


   - Entrevista

   - Opinión


Los campos serían los siguientes (muy similares en todos los casos):








|Noticia|Reportaje|Entrevista|Opinión|
|---|---|---|---|
|Título (255 caracteres<br>de máximo)||||
|Autor/es||||
|Visualizador<br>- Noticia<br>- Noticia grande<br>- Noticia pequeña|Visualizador<br>- Reportaje<br>- Reportaje especial<br>- Reportaje grande|Visualizador<br>- Entrevista<br>- Entrevista doble/<br>triple<br>- Entrevista grande||
|Kategoriak||||
|Etiquetas||||
|Autor libre||||
|||Entrevistado||
|Subtítulo (255<br>caracteres de<br>máximo)||||
|Cintillo||||
|Lugar||||
|Cuerpo||||
|Imagen||||
|Pie de foto||||
|Código embed||||
|Vídeo||||
|Audio||||
|Texto patrocinador||||
|Enlace patrocinador||||
|Imagen patrocinador||||



Se han resaltado en verde los campos que debería tener en cuenta el CMS de la
nueva plataforma. Y en amarillo los campos sobre los que tengo dudas.


Los datos del campo visualizador creo que no son necesarios porque no hay
pretensión de sofisticar el diseño con distintos tipos de noticias, entrevistas o
reportajes.


No creo que haya correspondencia de categorías en los dos proyectos, por lo que no
veo necesario llevar las categorías de Berria a Musika Berria. Otra cosa es que Musika
Berria tenga sus propias categorías.


Sí creo que habría que preveer transferir el vídeo principal adjunto a un artículo. Pero
tengo dudas sobre el audio, porque es algo que no utilizamos.


Los campos de patrocinio no serían necesarios, porque no está previsto publicar
contenido patrocinado en Musika Berria.


CONCIERTOS


En el actual BADOK tenemos una sección de agenda de conciertos. Se trata de un
servicio sencillo para consultar los próximos servicios. Los datos se pueden cargar de
dos maneras: manualmente y semiautomáticamente desde la API de Kulturklik.


Los campos de la ficha de cada concierto son los siguientes:

|KONTZERTUA|Col2|Col3|Col4|
|---|---|---|---|
||Titular|||
||Texto|||
||Resumen (entradilla)|||
||Taldea|(Seleccionable)|Al seleccionar el<br>grupo el concierto<br>también aparece en<br>su página, además<br>de en la sección de<br>agenda.|
||Fecha|||
||Localidad|||
||Lugar|||
||Horario|||
||Precio|||
||Precio URL|(Venta de entradas)||



Es una estructura estándar, pero igual habría que darle una vuelta para ver cómo
solucionar mejor la casuística de los conciertos colectivos. En la ficha actual en el
campo Taldea (grupo) se pueden seleccionar tantos grupos como sean necesarios,
pero en la fitxa del concierto no se ven (la única forma es incluir los nombres en el
texto del cuerpo de la ficha).


ZUZENEAN


En el actual BADOK hay una sección dedicada a mostrar algunos conciertos grabados
en directo. Se trata de tres series de conciertos:
## - Organizada por la librería Garoa: conciertos acústicos con público en las librería

Garoa de Zarautz y Donostia.
## - Organizada por Naiz: sesiones grabadas en estudio, que incluyen entrevistas

breves.
## - Organizada por Elkar: sesiones grabadas en el estudio de Elkar.


En total son 34-35 conciertos, grabados y publicados en 2014, 2015 y 2016.


La ficha de los conciertos tiene la estructura siguiente:

|ZUZENEAN|Col2|Col3|Col4|
|---|---|---|---|
||Título|||
||Imagen|||
||Texto|||
||Fuente|(Organizador)||
||Resumen|(Entradilla)||
||Fecha|||
||Genero (musical)|||
||Lugar|||
||Iframe del vídeo|(Normalmente<br>Youtube)||
||Grupo|(Selector de la base<br>de datos de grupos)||



Con el paso del tiempo el valor de estas grabaciones es relativo. Tienen su encanto,
reflejan un momento concreto de ciertos grupos o artistas (algunos sobradamente
conocidos como Berri Txarrak, Anari o Eñaut Elorrieta).


En la nueva plataforma, en principio, debería haber un espacio para mostrar este tipo
de grabaciones de conciertos. Por ejemplo, con motivo del 15. aniversario de Badok
se grabó una sesión en directo en la redacción de Berria que encaja perfectamente.
Habría que tener en cuenta la inclusión de conciertos aislados (que no fuesen parte
de una serie).


¿NUEVAS SECCIONES?


¿Habrán nuevas secciones con estructura particular en la nueva plataforma?


Creo que habría que contemplar una sección de clips o vídeos verticales cortos. Este
tipo de vídeos con estilo de redes sociales mostrarían píldoras de entrevistas (el
podcast de la plataforma publicará una entrevista cada 15 días) o mensajes
expresamente grabados por los artistas para hacer anuncios o compartir contenido
(como hacen en las redes sociales).


