from django.contrib import admin
from django.urls import path, include

urlpatterns = [
    path('admin/', admin.site.urls),
    # enruta todas las URLs de la app web a la raíz
    path('', include('web.urls')),
]
