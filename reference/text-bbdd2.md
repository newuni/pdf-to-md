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


