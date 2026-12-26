# Seslendirme kuralları (tempo ve vurgu)

1. Ölçüm: her üretimden sonra `python3 tempo.py <dir>`. Hece/sn, konuşmacı medyanından %12'den fazla saparsa satır yeniden üretilir (`python3 gen.py <dir> <no...>`).
   Bilinçli yavaşlatılan vurgu satırları (final, ters köşe) istisnadır; listede not düşülür.
2. Duraklar korunur: gen.py artık yalnızca baş/son sessizliği kırpıyor, cümle içi nefesler kalıyor.
3. Tutarlılık: anlatıcı stability 0.5, style 0.3, speed 1.05; sabit seed; komşu satırlar previous_text/next_text ile bağlanıyor.
4. Metin yazımı:
   - Uzun cümleyi ikiye böl (en çok ~14 kelime). İsim ve sayı yığılan cümleler hızlanıyor.
   - Ters köşeden önce virgül ya da üç nokta: "Ama... imparator ona ödeme yapamadı."
   - Kanca ve final yavaş ve tok; ara anlatım akıcı; Atlas satırları enerjik.
   - Vurgulanacak kelime cümle sonuna alınır: "Kale sadece dört buçuk ayda bitti."
5. Kontrol: STT ile metin doğrulaması + tempo.py raporu birlikte yapılır.
