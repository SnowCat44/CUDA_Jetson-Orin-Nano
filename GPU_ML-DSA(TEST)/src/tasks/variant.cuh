/*
 * src/tasks/variant.cuh  ---  coop 빌드 2벌의 이름 구분
 *
 * 같은 소스 (wshake.cu, tasks.cu, coop.cu) 를 두 번 컴파일
 *   기본 빌드 : 레지스터 제한 없음. 스레드당 약 170개 → SM 당 블록 2개까지 (Sign 용)
 *   r128 빌드 : -DCOOP_R128 -maxrregcount=128. SM 당 블록 4개까지 (KeyGen, Verify 용)
 * 두 빌드의 함수 이름이 겹치지 않도록 r128 빌드의 함수는 이름공간 r128 안에 정의
 * inline namespace 이므로 호출하는 쪽 코드 (wk::init, tk::b_kg_row 등) 는 그대로 사용
 */
#pragma once

#ifdef COOP_R128
#define VARIANT_BEGIN inline namespace r128 {
#define VARIANT_END   }
#else
#define VARIANT_BEGIN
#define VARIANT_END
#endif
